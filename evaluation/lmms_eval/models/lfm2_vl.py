"""
LFM2-VL Model Wrapper for lmms-eval
Supports LiquidAI/LFM2-VL-450M and LFM2-VL-1.6B
Requires transformers >= 4.57
"""

import torch
from typing import List, Optional, Tuple, Union
from PIL import Image
from lmms_eval.api.instance import Instance
from lmms_eval.api.model import lmms
from lmms_eval.api.registry import register_model
from loguru import logger

@register_model("lfm2_vl")
class LFM2VL(lmms):
    """
    LFM2-VL Vision-Language Model from Liquid AI
    """
    
    def __init__(
        self,
        pretrained: str = "LiquidAI/LFM2-VL-450M",
        device: str = "cuda",
        device_map: str = "auto",
        batch_size: int = 1,
        trust_remote_code: bool = True,
        torch_dtype: str = "bfloat16",
        max_new_tokens: int = 512,
        **kwargs,
    ):
        super().__init__()
        
        # Import here to allow transformers upgrade
        from transformers import AutoProcessor, AutoModelForImageTextToText
        
        self._model_name = pretrained
        self._batch_size = batch_size
        self._max_new_tokens = max_new_tokens
        
        if torch_dtype == "bfloat16":
            self._dtype = torch.bfloat16
        elif torch_dtype == "float16":
            self._dtype = torch.float16
        else:
            self._dtype = torch.float32
        
        logger.info(f"Loading LFM2-VL model: {pretrained}")
        
        self._processor = AutoProcessor.from_pretrained(pretrained)
        
        self._model = AutoModelForImageTextToText.from_pretrained(
            pretrained,
            torch_dtype=self._dtype,
            device_map=device_map,
        )
        
        self._model.eval()
        self._device = next(self._model.parameters()).device
        
        logger.info(f"LFM2-VL loaded on device: {self._device}")
    
    @property
    def batch_size(self) -> int:
        return self._batch_size
    
    @property
    def device(self) -> str:
        return str(self._device)
    
    def _generate_single(self, context: str, image: Optional[Image.Image], max_tokens: int) -> str:
        try:
            # Build messages for chat template
            if image is not None:
                messages = [
                    {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": context}]}
                ]
                prompt = self._processor.apply_chat_template(messages, add_generation_prompt=True)
                inputs = self._processor(text=prompt, images=[image], return_tensors="pt")
            else:
                messages = [
                    {"role": "user", "content": [{"type": "text", "text": context}]}
                ]
                prompt = self._processor.apply_chat_template(messages, add_generation_prompt=True)
                inputs = self._processor(text=prompt, return_tensors="pt")
            
            inputs = {k: v.to(self._device) if hasattr(v, 'to') else v for k, v in inputs.items()}
            
            if 'pixel_values' in inputs and inputs['pixel_values'] is not None:
                inputs['pixel_values'] = inputs['pixel_values'].to(self._dtype)
            
            with torch.inference_mode():
                outputs = self._model.generate(
                    **inputs,
                    max_new_tokens=max_tokens,
                    do_sample=False,
                )
            
            input_len = inputs["input_ids"].shape[1]
            generated_text = self._processor.decode(
                outputs[0][input_len:],
                skip_special_tokens=True,
            )
            return generated_text.strip()
            
        except Exception as e:
            logger.error(f"Generation error: {e}")
            import traceback
            traceback.print_exc()
            return ""
    
    def generate_until(self, requests: List[Instance]) -> List[str]:
        results = []
        
        for request in requests:
            context = request.arguments[0]
            gen_kwargs = request.arguments[1] if len(request.arguments) > 1 else {}
            
            visuals = getattr(request, 'visuals', None) or getattr(request, 'visual_inputs', None)
            
            image = None
            if visuals is not None and len(visuals) > 0:
                img = visuals[0] if isinstance(visuals, list) else visuals
                if isinstance(img, str):
                    image = Image.open(img).convert("RGB")
                elif isinstance(img, Image.Image):
                    image = img.convert("RGB")
                else:
                    try:
                        image = Image.fromarray(img).convert("RGB")
                    except:
                        image = None
            
            max_tokens = gen_kwargs.get("max_new_tokens", self._max_new_tokens)
            result = self._generate_single(context, image, max_tokens)
            results.append(result)
        
        return results
    
    def generate_until_multi_round(self, requests: List[Instance]) -> List[str]:
        return self.generate_until(requests)
    
    def loglikelihood(self, requests: List[Instance]) -> List[Tuple[float, bool]]:
        raise NotImplementedError("LFM2-VL uses generate_until for evaluation")
    
    def tok_encode(self, string: str) -> List[int]:
        return self._processor.tokenizer.encode(string)
    
    def tok_decode(self, tokens: List[int]) -> str:
        return self._processor.tokenizer.decode(tokens)
    
    def flatten(self, input_list):
        flat_list = []
        for item in input_list:
            if isinstance(item, list):
                flat_list.extend(self.flatten(item))
            else:
                flat_list.append(item)
        return flat_list
