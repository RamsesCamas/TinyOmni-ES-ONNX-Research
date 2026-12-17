"""Referencia en PyTorch de TinyOmni-ES con exactamente las mismas entradas que el pipeline ONNX:
inputs_embeds [1,S,1024] + position_ids [3,1,S] → decoder con caché → greedy.

La secuencia se arma como en el entrenamiento (MultimodalUnifiedEncoders/src/tinyomni_unified.py:222-305):
  Preguntar: <|audio_start|> <|audio_pad|>×N <|audio_end|> + chat(user: [imagen, texto]) + generation prompt
  Describir: chat(user: [imagen, texto]) + generation prompt
Posiciones: "mrope" (get_rope_index nativo de Qwen3.5) o "1d" (arange; es lo que vio Preguntar en la Phase 2,
porque ese forward solo pasaba inputs_embeds).
"""
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration, WhisperFeatureExtractor, WhisperModel

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import WHISPER_LOCAL, WORK  # noqa: E402
from tinyomni_audio import N_SAMPLES_30S, load_projector  # noqa: E402

MAX_PIXELS = 256 * 28 * 28  # el valor del entrenamiento (tinyomni_unified.py:122)


@dataclass
class Prepared:
    input_ids: torch.Tensor  # [1,S]
    inputs_embeds: torch.Tensor  # [1,S,1024] float32
    position_ids: torch.Tensor  # [3,1,S]
    next_position: int
    image_embeds: torch.Tensor | None
    audio_embeds: torch.Tensor | None
    pixel_values: torch.Tensor | None
    image_grid_thw: torch.Tensor | None


class TorchRef:
    def __init__(self, device="cuda", llm_dtype=torch.float32, whisper_dtype=torch.float16):
        self.dev = device
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(WORK / "tinyomni_fixed"), dtype=llm_dtype, attn_implementation="sdpa").to(device).eval()
        self.proc = AutoProcessor.from_pretrained(str(WORK / "tinyomni_fixed"), max_pixels=MAX_PIXELS)
        self.tok = self.proc.tokenizer
        self.fe = WhisperFeatureExtractor.from_pretrained(str(WHISPER_LOCAL))
        self.whisper_dtype = whisper_dtype
        self.whisper = WhisperModel.from_pretrained(str(WHISPER_LOCAL), dtype=whisper_dtype).encoder.to(device).eval()
        self.projector = load_projector(WORK / "tinyomni_fixed" / "audio_projector.pt", device)
        t = self.tok.convert_tokens_to_ids
        self.ids = {k: t(v) for k, v in dict(audio_pad="<|audio_pad|>", audio_start="<|audio_start|>",
                                               audio_end="<|audio_end|>", image_pad="<|image_pad|>",
                                               im_end="<|im_end|>", eot="<|endoftext|>").items()}
        self.eos = {self.ids["im_end"], self.ids["eot"]}

    # --- etapas ---
    @torch.no_grad()
    def audio_embeds(self, pcm: np.ndarray) -> torch.Tensor:
        """pcm float32 [N] a 16 kHz. Se rellena a 30 s como en el entrenamiento (WhisperFeatureExtractor)."""
        assert pcm.ndim == 1 and len(pcm) <= N_SAMPLES_30S
        mel = self.fe(pcm, sampling_rate=16000, return_tensors="pt").input_features.to(self.dev)
        feats = self.whisper(mel.to(self.whisper_dtype)).last_hidden_state
        return self.projector(feats.float())  # [1,1500,1024]

    def chat_text(self, text: str) -> str:
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
        return self.proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

    @torch.no_grad()
    def prepare(self, image: Image.Image, text: str, pcm: np.ndarray | None, positions: str = "mrope") -> Prepared:
        assert image.size == (448, 448) and image.mode == "RGB"
        enc = self.proc(text=[self.chat_text(text)], images=[image], return_tensors="pt")
        ids = enc["input_ids"].to(self.dev)
        a = None
        if pcm is not None:
            a = self.audio_embeds(pcm)
            prefix = torch.tensor([[self.ids["audio_start"]] + [self.ids["audio_pad"]] * a.shape[1] + [self.ids["audio_end"]]],
                                  device=self.dev)
            ids = torch.cat([prefix, ids], 1)
        m = self.model.model
        e = m.get_input_embeddings()(ids).float()
        pv, grid = enc["pixel_values"].to(self.dev), enc["image_grid_thw"].to(self.dev)
        img = torch.cat(m.get_image_features(pv, grid, return_dict=True).pooler_output, 0).float()
        mask = (ids == self.ids["image_pad"]).unsqueeze(-1).expand_as(e)
        assert int((ids == self.ids["image_pad"]).sum()) == img.shape[0]
        e = e.masked_scatter(mask, img)
        if a is not None:
            amask = (ids == self.ids["audio_pad"]).unsqueeze(-1).expand_as(e)
            e = e.masked_scatter(amask, a.reshape(-1, a.shape[-1]).float())
        S = ids.shape[1]
        if positions == "mrope":
            pos, _ = m.get_rope_index(ids, image_grid_thw=grid, attention_mask=torch.ones_like(ids))
        elif positions == "1d":
            pos = torch.arange(S, device=self.dev).view(1, 1, -1).expand(3, 1, -1).clone()
        else:
            raise ValueError(positions)
        return Prepared(ids, e, pos, int(pos.max()) + 1, img, a, pv, grid)

    @torch.no_grad()
    def greedy(self, p: Prepared, max_new_tokens: int = 200, return_first_logits=False):
        lm = self.model.model.language_model
        head = self.model.lm_head
        dt = next(lm.parameters()).dtype
        S = p.inputs_embeds.shape[1]
        out = lm(inputs_embeds=p.inputs_embeds.to(dt), position_ids=p.position_ids,
                 attention_mask=torch.ones(1, S, dtype=torch.long, device=self.dev), use_cache=True)
        cache = out.past_key_values
        logits = head(out.last_hidden_state[:, -1]).float()
        first_logits = logits[0].clone()
        toks, nxt_pos, L = [], p.next_position, S
        for _ in range(max_new_tokens):
            t = int(logits.argmax(-1))
            if t in self.eos:
                break
            toks.append(t)
            e = self.model.model.get_input_embeddings()(torch.tensor([[t]], device=self.dev)).to(dt)
            pos = torch.full((3, 1, 1), nxt_pos, dtype=torch.long, device=self.dev)
            L += 1
            out = lm(inputs_embeds=e, position_ids=pos, past_key_values=cache,
                     attention_mask=torch.ones(1, L, dtype=torch.long, device=self.dev), use_cache=True)
            cache = out.past_key_values
            logits = head(out.last_hidden_state[:, -1]).float()
            nxt_pos += 1
        if return_first_logits:
            return toks, first_logits
        return toks

    def decode(self, toks):
        return self.tok.decode(toks, skip_special_tokens=True)


def square_448(img: Image.Image) -> Image.Image:
    """Recorte cuadrado centrado y escalado bicúbico a 448×448: lo mismo que hará la app con CameraX."""
    img = img.convert("RGB")
    w, h = img.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    return img.crop((left, top, left + s, top + s)).resize((448, 448), Image.BICUBIC)
