import os
import mimetypes
from typing import List, Dict, Any
from PIL import Image
import cv2
import whisper
import PyPDF2
import docx
from transformers import BlipProcessor, BlipForConditionalGeneration
import torch

class DocumentProcessor:
    def __init__(self):
        self.whisper_model = whisper.load_model("base")
        
        # Load BLIP for image captioning
        self.blip_processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        self.blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        
    async def process_file(self, file_path: str) -> Dict[str, Any]:
        """Process a single file and extract text/content"""
        mime_type, _ = mimetypes.guess_type(file_path)
        
        if mime_type:
            if mime_type.startswith('text/'):
                return await self._process_text_file(file_path)
            elif mime_type == 'application/pdf':
                return await self._process_pdf(file_path)
            elif mime_type.startswith('image/'):
                return await self._process_image(file_path)
            elif mime_type.startswith('audio/'):
                return await self._process_audio(file_path)
            elif mime_type.startswith('video/'):
                return await self._process_video(file_path)
            elif mime_type == 'application/vnd.openxmlformats-officedocument.wordprocessingml.document':
                return await self._process_docx(file_path)
        
        return {"content": "", "type": "unknown", "metadata": {"file_path": file_path}}
    
    async def _process_text_file(self, file_path: str) -> Dict[str, Any]:
        """Process text files"""
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        return {
            "content": content,
            "type": "text",
            "metadata": {"file_path": file_path, "file_type": "text"}
        }
    
    async def _process_pdf(self, file_path: str) -> Dict[str, Any]:
        """Process PDF files"""
        content = ""
        with open(file_path, 'rb') as f:
            pdf_reader = PyPDF2.PdfReader(f)
            for page in pdf_reader.pages:
                content += page.extract_text()
        
        return {
            "content": content,
            "type": "pdf",
            "metadata": {"file_path": file_path, "file_type": "pdf"}
        }
    
    async def _process_docx(self, file_path: str) -> Dict[str, Any]:
        """Process Word documents"""
        doc = docx.Document(file_path)
        content = "\n".join([paragraph.text for paragraph in doc.paragraphs])
        
        return {
            "content": content,
            "type": "docx",
            "metadata": {"file_path": file_path, "file_type": "docx"}
        }
    
    async def _process_image(self, file_path: str) -> Dict[str, Any]:
        """Process images using BLIP for captioning"""
        try:
            image = Image.open(file_path)
            inputs = self.blip_processor(image, return_tensors="pt")
            
            with torch.no_grad():
                out = self.blip_model.generate(**inputs, max_length=100)
            
            caption = self.blip_processor.decode(out[0], skip_special_tokens=True)
            
            return {
                "content": f"Image description: {caption}",
                "type": "image",
                "metadata": {"file_path": file_path, "file_type": "image", "caption": caption}
            }
        except Exception as e:
            return {
                "content": f"Image file: {os.path.basename(file_path)}",
                "type": "image",
                "metadata": {"file_path": file_path, "file_type": "image", "error": str(e)}
            }
    
    async def _process_audio(self, file_path: str) -> Dict[str, Any]:
        """Process audio files using Whisper"""
        try:
            result = self.whisper_model.transcribe(file_path)
            return {
                "content": result["text"],
                "type": "audio",
                "metadata": {"file_path": file_path, "file_type": "audio", "language": result.get("language")}
            }
        except Exception as e:
            return {
                "content": f"Audio file: {os.path.basename(file_path)}",
                "type": "audio",
                "metadata": {"file_path": file_path, "file_type": "audio", "error": str(e)}
            }
    
    async def _process_video(self, file_path: str) -> Dict[str, Any]:
        """Process video files (extract audio and some frames)"""
        try:
            # Extract audio for transcription
            audio_result = self.whisper_model.transcribe(file_path)
            
            # Extract a few frames for image analysis
            cap = cv2.VideoCapture(file_path)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS)
            
            # Extract frames at 10-second intervals
            frames_to_extract = [int(fps * i * 10) for i in range(min(6, int(frame_count / (fps * 10))))]
            
            frame_descriptions = []
            for frame_num in frames_to_extract:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
                ret, frame = cap.read()
                if ret:
                    # Convert to PIL Image
                    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil_image = Image.fromarray(frame_rgb)
                    
                    # Generate caption
                    inputs = self.blip_processor(pil_image, return_tensors="pt")
                    with torch.no_grad():
                        out = self.blip_model.generate(**inputs, max_length=50)
                    caption = self.blip_processor.decode(out[0], skip_special_tokens=True)
                    frame_descriptions.append(f"Frame at {frame_num/fps:.1f}s: {caption}")
            
            cap.release()
            
            content = f"Video transcription: {audio_result['text']}\n\nVisual content:\n" + "\n".join(frame_descriptions)
            
            return {
                "content": content,
                "type": "video",
                "metadata": {
                    "file_path": file_path,
                    "file_type": "video",
                    "duration": frame_count / fps,
                    "language": audio_result.get("language")
                }
            }
        except Exception as e:
            return {
                "content": f"Video file: {os.path.basename(file_path)}",
                "type": "video",
                "metadata": {"file_path": file_path, "file_type": "video", "error": str(e)}
            }
