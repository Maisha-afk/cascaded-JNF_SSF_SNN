import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np
import pytorch_lightning as pl
import torch
from torch import nn
from torch.optim import Adam
from pesq import pesq
from pystoi import stoi

from models.exp_enhancement import EnhancementExp
from models.models import JNF_SSF

# Make SESNNet available as "src.*"
_SESNNET_ROOT = os.path.join(os.path.dirname(os.path.dirname(__file__)), "SESNNet")
if _SESNNET_ROOT not in sys.path:
    sys.path.insert(0, _SESNNET_ROOT)

from src.model.SpikingModel import UNetSNN
from src.model.SurrogateGradient import SuperSpike, SigmoidDerivative, ATan, PiecewiseLinear, SpikeFunc
from src.evaluation.composite import SSNR


class JNFSSFSNNExp(EnhancementExp):
    """
    End-to-end JNF-SSF -> SNN training pipeline.
    Input: multi-channel noisy waveform
    Output: enhanced waveform (after SNN refinement)
    """

    def __init__(
        self,
        jnf_config: dict,
        snn_config: dict,
        stft_length: int,
        stft_shift: int,
        learning_rate: float,
        weight_decay: float,
        loss_type: str = "sisdr",
        reference_channel: int = 0,
        scheduler_type: Optional[str] = None,
        scheduler_params: Optional[dict] = None,
    ):
        super().__init__(
            model=None,
            cirm_comp_K=jnf_config.get("cirm_comp_K", 10),
            cirm_comp_C=jnf_config.get("cirm_comp_C", 0.1),
            scheduler_type=scheduler_type,
            scheduler_params=scheduler_params,
        )

        self.stft_length = stft_length
        self.stft_shift = stft_shift
        self.reference_channel = reference_channel

        # JNF-SSF
        self.jnf = JNF_SSF(**jnf_config["network"])
        self.n_cond_emb_dim = jnf_config["network"]["n_cond_emb_dim"]
        self.condition_enc_type = jnf_config.get("condition_enc_type", "index")
        self.cond_arange_params = jnf_config.get("cond_arange_params", None)

        # SNN (SESNNet UNetSNN)
        self.snn = self._build_snn(snn_config)

        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.loss_type = loss_type

        self._reset_test_metrics()

    def _reset_test_metrics(self):
        self.test_metrics = {
            "pesq": [],
            "stoi": [],
            "si_sdr": [],
            "snr_enh": [],
            "snr_noisy": [],
        }

    def _build_snn(self, cfg: dict) -> nn.Module:
        surrogate_name = cfg.get("surrogate_name", "ATan")
        if surrogate_name == "SuperSpike":
            spike_fn = SuperSpike
        elif surrogate_name == "SigmoidDerivative":
            spike_fn = SigmoidDerivative
        elif surrogate_name == "PiecewiseLinear":
            spike_fn = PiecewiseLinear
        elif surrogate_name == "SpikeFunc":
            spike_fn = SpikeFunc
        else:
            spike_fn = ATan

        neuron_model = cfg.get("neuron_model", "lif")
        neuron_parameters = self._build_neuron_parameters(cfg)
        weight_init = {
            "weight_mean": cfg.get("weight_mean", 0.0),
            "weight_std": cfg.get("weight_std", 0.2),
            "weight_gain": cfg.get("weight_gain", 5.0),
            "weight_init_dist": cfg.get("weight_init_dist", "normal_"),
        }

        input_dim = cfg.get("input_dim", self.stft_length // 2)
        nb_steps_bin = cfg.get("nb_steps_bin", None)
        if nb_steps_bin is None:
            nb_steps_bin = int(np.floor((cfg["meta_frame_length"] / self.stft_shift) + 1))

        model = UNetSNN(
            input_dim=input_dim,
            hidden_channels_list=cfg.get("hidden_channels_list", None),
            output_dim=input_dim,
            kernel_size=cfg.get("kernel_size", (3, 3)),
            stride=cfg.get("stride", (1, 1)),
            padding=cfg.get("padding", None),
            dilation=cfg.get("dilation", (1, 1)),
            bias=cfg.get("bias", True),
            padding_mode=cfg.get("padding_mode", "zeros"),
            pooling_flag=cfg.get("pooling_flag", False),
            pooling_type=cfg.get("pooling_type", "max"),
            use_same_layer=cfg.get("use_same_layer", False),
            nb_steps=nb_steps_bin,
            truncated_bptt_ratio=cfg.get("truncated_bptt_ratio", None),
            spike_fn=spike_fn,
            neuron_model=neuron_model,
            neuron_parameters=neuron_parameters,
            weight_init=weight_init,
            upsample_mode=cfg.get("upsample_mode", "nearest"),
            scale_flag=cfg.get("scale_flag", True),
            scale_factor=cfg.get("scale_factor", 1.0),
            bn_flag=cfg.get("bn_flag", False),
            dropout_flag=cfg.get("dropout_flag", False),
            dropout_p=cfg.get("dropout_p", 0.1),
            device=self.device,
            dtype=torch.float32,
            skip_connection_type=cfg.get("skip_connection_type", "cat_"),
            use_intermediate_output=cfg.get("use_intermediate_output", False),
        )
        return model

    def _build_neuron_parameters(self, cfg: dict) -> dict:
        neuron_model = cfg.get("neuron_model", "lif")
        time_step = cfg.get("time_step", 0.001)
        tau_syn = cfg.get("tau_syn", 0.00034)
        tau_mem = cfg.get("tau_mem", 0.00034)
        tau_syn_out = cfg.get("tau_syn_out", 0.00034)
        tau_mem_out = cfg.get("tau_mem_out", 0.00034)
        tau = cfg.get("tau", 20.0)
        k = cfg.get("k", 1.0)

        params = {
            "train_neuron_parameters": cfg.get("train_neuron_parameters", False),
            "neuron_parameters_init_dist": cfg.get("neuron_parameters_init_dist", "normal_"),
            "decay_input": cfg.get("decay_input", False),
            "recurrent_flag": cfg.get("recurrent_flag", False),
            "reset_mode": cfg.get("reset_mode", "soft_reset"),
            "detach_reset": cfg.get("detach_reset", False),
            "membrane_threshold": cfg.get("membrane_threshold", 1.0),
        }

        if neuron_model in ["lif", "klif"]:
            params["alpha"] = float(np.exp(-time_step / tau_syn))
            params["beta"] = float(np.exp(-time_step / tau_mem))
            params["alpha_out"] = float(np.exp(-time_step / tau_syn_out))
            params["beta_out"] = float(np.exp(-time_step / tau_mem_out))
            if neuron_model == "klif":
                params["k"] = k
        elif neuron_model == "plif":
            params["alpha"] = -np.log(tau - 1)
            params["beta"] = -np.log(tau - 1)
            params["alpha_out"] = -np.log(tau - 1)
            params["beta_out"] = -np.log(tau - 1)

        return params

    def encode_condition(self, target_dirs: torch.Tensor) -> torch.Tensor:
        if self.condition_enc_type == "index":
            return torch.nn.functional.one_hot(target_dirs, self.n_cond_emb_dim).float()
        if self.condition_enc_type == "arange":
            assert self.cond_arange_params is not None, "cond_arange_params is required for arange encoding"
            start, stop, step = self.cond_arange_params
            angles = range(start, stop, step)
            angle_index_map = dict(zip(angles, range(len(angles))))
            index_mapped = target_dirs.cpu().apply_(angle_index_map.get).to(self.device)
            return torch.nn.functional.one_hot(index_mapped, self.n_cond_emb_dim).float()
        return torch.nn.functional.one_hot(target_dirs, self.n_cond_emb_dim).float()

    def _snn_forward(self, waveform: torch.Tensor) -> torch.Tensor:
        # waveform: [B, S] or [B, 1, S]
        if waveform.dim() == 3:
            waveform = waveform[:, 0, :]
        stft = self.get_stft_rep(waveform)[0]  # [B, F, T], complex
        mag = torch.abs(stft)
        phase = torch.angle(stft)
        mag = mag[:, :-1, :]  # drop last bin
        phase = phase[:, :-1, :]

        mag = mag.unsqueeze(1)  # [B, 1, F, T]
        self.snn.init_state(mag.shape[0])
        self.snn.init_rec()
        cleaned_mag, _ = self.snn(mag)

        # reconstruct with phase
        cleaned_mag = cleaned_mag.squeeze(1)
        cleaned_complex = torch.complex(
            cleaned_mag * torch.cos(phase),
            cleaned_mag * torch.sin(phase),
        )
        cleaned_complex = torch.cat((cleaned_complex, cleaned_complex[:, -1:, :]), dim=1)
        enhanced_td = self.get_td_rep(cleaned_complex)[0]
        return enhanced_td

    def shared_step(self, batch, batch_idx, stage: str):
        noisy_td = batch["noisy_td"].to(self.device)
        clean_td = batch["clean_td"].to(self.device)
        target_dirs = batch.get("target_dir", torch.zeros(noisy_td.shape[0], dtype=torch.long)).to(self.device)

        # JNF-SSF stage
        noisy_stft = self.get_stft_rep(noisy_td)[0]
        stacked_noisy_stft = torch.concat((torch.real(noisy_stft), torch.imag(noisy_stft)), dim=1)
        target_dirs_enc = self.encode_condition(target_dirs)

        if self.jnf.output_type == "IRM":
            irm_speech_mask = self.jnf(stacked_noisy_stft, target_dirs_enc, device=self.device)
            speech_mask = irm_speech_mask
        elif self.jnf.output_type == "CRM":
            stacked_speech_mask = self.jnf(stacked_noisy_stft, target_dirs_enc, device=self.device)
            speech_mask, _ = self.get_complex_masks_from_stacked(stacked_speech_mask)
        else:
            raise ValueError(f"Unsupported output type {self.jnf.output_type}")

        est_clean_stft = noisy_stft[:, self.reference_channel, ...] * speech_mask
        est_clean_td = self.get_td_rep(est_clean_stft)[0]

        # SNN stage
        est_clean_td_snn = self._snn_forward(est_clean_td)

        # loss (SI-SDR by default)
        if self.loss_type == "sisdr":
            loss = -torch.mean(self.compute_global_si_sdr(est_clean_td_snn, clean_td[:, 0, :]))
        else:
            loss = torch.mean(torch.abs(est_clean_td_snn - clean_td[:, 0, :]))

        on_step = True if stage == "train" else False
        self.log(f"{stage}/loss", loss, on_step=on_step, on_epoch=True, prog_bar=True, sync_dist=True)

        if stage == "test":
            self._accumulate_test_metrics(
                noisy_td[:, self.reference_channel, :],
                est_clean_td_snn,
                clean_td[:, self.reference_channel, :],
            )

        return loss

    def training_step(self, batch, batch_idx):
        return self.shared_step(batch, batch_idx, stage="train")

    def validation_step(self, batch, batch_idx):
        return self.shared_step(batch, batch_idx, stage="val")

    def test_step(self, batch, batch_idx):
        return self.shared_step(batch, batch_idx, stage="test")

    def _accumulate_test_metrics(self, noisy: torch.Tensor, enhanced: torch.Tensor, clean: torch.Tensor):
        noisy_np = noisy.detach().cpu().numpy()
        enhanced_np = enhanced.detach().cpu().numpy()
        clean_np = clean.detach().cpu().numpy()

        for i in range(clean_np.shape[0]):
            ref = clean_np[i]
            enh = enhanced_np[i]
            noi = noisy_np[i]

            min_len = min(ref.shape[-1], enh.shape[-1], noi.shape[-1])
            ref = ref[:min_len]
            enh = enh[:min_len]
            noi = noi[:min_len]

            try:
                self.test_metrics["pesq"].append(pesq(16000, ref, enh, "wb"))
            except Exception:
                self.test_metrics["pesq"].append(np.nan)
            try:
                self.test_metrics["stoi"].append(stoi(ref, enh, 16000, False))
            except Exception:
                self.test_metrics["stoi"].append(np.nan)

            si_sdr = self.compute_global_si_sdr(
                torch.from_numpy(enh).unsqueeze(0),
                torch.from_numpy(ref).unsqueeze(0),
            ).item()
            self.test_metrics["si_sdr"].append(si_sdr)

            snr_enh, _ = SSNR(ref, enh, 16000)
            snr_noi, _ = SSNR(ref, noi, 16000)
            self.test_metrics["snr_enh"].append(snr_enh)
            self.test_metrics["snr_noisy"].append(snr_noi)

    def on_test_epoch_end(self):
        pesq_mean = float(np.nanmean(self.test_metrics["pesq"]))
        stoi_mean = float(np.nanmean(self.test_metrics["stoi"]))
        si_sdr_mean = float(np.mean(self.test_metrics["si_sdr"]))
        snr_enh_mean = float(np.mean(self.test_metrics["snr_enh"]))
        snr_noi_mean = float(np.mean(self.test_metrics["snr_noisy"]))
        osinr = snr_enh_mean - snr_noi_mean

        self.log("test/pesq", pesq_mean, prog_bar=True)
        self.log("test/stoi", stoi_mean, prog_bar=True)
        self.log("test/si_sdr", si_sdr_mean, prog_bar=True)
        self.log("test/snr", snr_enh_mean, prog_bar=True)
        self.log("test/osinr", osinr, prog_bar=True)

        print(f"\nTest metrics: PESQ={pesq_mean:.3f} STOI={stoi_mean:.3f} SI-SDR={si_sdr_mean:.2f} "
              f"SNR={snr_enh_mean:.2f} OSINR={osinr:.2f}")

        self._reset_test_metrics()

    def configure_optimizers(self):
        opt = Adam(self.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay)
        if self.scheduler_type == "ReduceLROnPlateau":
            lr_scheduler = {
                "scheduler": torch.optim.lr_scheduler.ReduceLROnPlateau(opt, **self.scheduler_params),
                "monitor": "val/loss",
                "name": "lr_schedule",
            }
            return {"optimizer": opt, "lr_scheduler": lr_scheduler}
        if self.scheduler_type == "MultiStepLR":
            lr_scheduler = {
                "scheduler": torch.optim.lr_scheduler.MultiStepLR(opt, **self.scheduler_params),
                "name": "lr_schedule",
            }
            return {"optimizer": opt, "lr_scheduler": lr_scheduler}
        return opt
