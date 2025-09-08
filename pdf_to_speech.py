from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse
import pdfplumber
import pytesseract
from pdf2image import convert_from_path
from TTS.api import TTS
from pydub import AudioSegment
import os
from pathlib import Path
import re
from tqdm import tqdm
import torch
import soundfile as sf
import warnings
import shutil
import uuid

# Suppress all warnings
warnings.filterwarnings("ignore")

# Initialize FastAPI app
app = FastAPI(title="Voice Cloning API")

# Define valid vocabulary
VALID_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789 .,!?-")

# Set device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Running on device: {device}")

# Directory for voice samples
VOICE_STORAGE_PATH = "voice_samples"
os.makedirs(VOICE_STORAGE_PATH, exist_ok=True)

# Utility functions (modified from original code)
def convert_audio_to_wav(input_path, output_path=None):
    try:
        supported_formats = ['mp3', 'm4a', 'flac', 'ogg', 'wma', 'aac', 'wav']
        file_extension = Path(input_path).suffix.lower().lstrip('.')
        
        if file_extension not in supported_formats:
            raise ValueError(f"Unsupported audio format: {file_extension}")
        
        if file_extension == 'wav':
            return input_path
            
        audio = AudioSegment.from_file(input_path)
        if output_path is None:
            output_path = str(Path(input_path).with_suffix('.wav'))
            
        audio.export(output_path, format="wav")
        return output_path
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error converting audio file: {str(e)}")

def clean_text(text):
    return ''.join(c if c in VALID_CHARS else ' ' for c in text)

def validate_audio_file(file_path):
    try:
        sf.read(file_path)
        return True
    except:
        return False

def extract_text_from_pdf(pdf_path, max_words=None):
    try:
        text = ""
        with tqdm(total=1, desc="Extracting text from PDF") as pbar:
            with pdfplumber.open(pdf_path) as pdf:
                for page in pdf.pages:
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + " "
            if not text.strip():
                images = convert_from_path(pdf_path)
                for img in images:
                    text += pytesseract.image_to_string(img) + " "
            pbar.update(1)
        text = text.strip()
        if max_words is not None:
            words = text.split()
            text = " ".join(words[:max_words])
        cleaned_text = clean_text(text)
        return cleaned_text or None
    except:
        raise HTTPException(status_code=400, detail="Error extracting text from PDF")

def split_text(text, max_length=1000):
    words = text.split()
    chunks = []
    current_chunk = []
    current_length = 0
    
    for word in words:
        if current_length + len(word) + 1 <= max_length:
            current_chunk.append(word)
            current_length += len(word) + 1
        else:
            chunks.append(" ".join(current_chunk))
            current_chunk = [word]
            current_length = len(word) + 1
    if current_chunk:
        chunks.append(" ".join(current_chunk))
    
    return chunks

def text_to_intermediate_audio(text, temp_output_base, output_dir):
    try:
        tts = TTS(model_name="tts_models/en/ljspeech/tacotron2-DDC", progress_bar=False, gpu=(device == "cuda"))
        chunks = split_text(text)
        temp_files = []
        
        with tqdm(total=len(chunks), desc="Generating intermediate audio") as pbar:
            for i, chunk in enumerate(chunks):
                temp_file = f"{output_dir}/{temp_output_base}_{i}.wav"
                tts.tts_to_file(text=chunk, file_path=temp_file)
                temp_files.append(temp_file)
                pbar.update(1)
        
        combined = AudioSegment.empty()
        for temp_file in temp_files:
            combined += AudioSegment.from_file(temp_file)
            os.remove(temp_file)
        
        combined_output = f"{output_dir}/{temp_output_base}.wav"
        combined.export(combined_output, format="wav")
        return combined_output
    except:
        raise HTTPException(status_code=500, detail="Error generating intermediate audio")

def clone_voice_to_audio(text, voice_sample, output_path):
    try:
        if not validate_audio_file(voice_sample):
            raise HTTPException(status_code=400, detail="Invalid voice sample")
        
        tts = TTS(model_name="tts_models/multilingual/multi-dataset/your_tts", progress_bar=False, gpu=(device == "cuda"))
        chunks = split_text(text)
        temp_files = []
        
        with tqdm(total=len(chunks), desc="Cloning voice") as pbar:
            for i, chunk in enumerate(chunks):
                temp_file = f"{os.path.dirname(output_path)}/cloned_temp_{i}.wav"
                tts.tts_to_file(text=chunk, file_path=temp_file, speaker_wav=voice_sample, language="en")
                temp_files.append(temp_file)
                pbar.update(1)
        
        combined = AudioSegment.empty()
        for temp_file in temp_files:
            combined += AudioSegment.from_file(temp_file)
            os.remove(temp_file)
        
        combined.export(output_path, format="wav")
        return output_path
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error cloning voice: {str(e)}")

# API Endpoints
@app.get("/health")
async def health_check():
    return {"status": "healthy", "device": device}

@app.post("/upload-voice")
async def upload_voice(file: UploadFile = File(...)):
    try:
        voice_id = str(uuid.uuid4())
        voice_path = os.path.join(VOICE_STORAGE_PATH, f"{voice_id}{Path(file.filename).suffix}")
        
        with open(voice_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        wav_path = convert_audio_to_wav(voice_path)
        if not wav_path:
            os.remove(voice_path)
            raise HTTPException(status_code=400, detail="Failed to convert audio to WAV")
            
        return {"voice_id": voice_id, "filename": os.path.basename(wav_path)}
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Error uploading voice: {str(e)}")

@app.post("/clone-voice")
async def clone_voice(voice_id: str, pdf_file: UploadFile = File(...), max_words: int = 1000):
    try:
        # Save PDF temporarily
        pdf_path = os.path.join("temp", f"{uuid.uuid4()}.pdf")
        os.makedirs("temp", exist_ok=True)
        with open(pdf_path, "wb") as buffer:
            shutil.copyfileobj(pdf_file.file, buffer)
        
        # Extract text
        text = extract_text_from_pdf(pdf_path, max_words)
        if not text:
            os.remove(pdf_path)
            raise HTTPException(status_code=400, detail="No text extracted from PDF")
        
        # Get voice sample
        voice_sample = os.path.join(VOICE_STORAGE_PATH, f"{voice_id}.wav")
        if not os.path.exists(voice_sample):
            os.remove(pdf_path)
            raise HTTPException(status_code=404, detail="Voice sample not found")
        
        # Create output directory
        output_dir = f"output_{voice_id}"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"cloned_{uuid.uuid4()}.wav")
        
        # Clone voice
        final_audio = clone_voice_to_audio(text, voice_sample, output_path)
        os.remove(pdf_path)
        
        if not final_audio:
            raise HTTPException(status_code=500, detail="Failed to clone voice")
            
        return FileResponse(final_audio, media_type="audio/wav", filename=os.path.basename(final_audio))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/text-to-speech")
async def text_to_speech(text: str, voice_id: str = None):
    try:
        output_dir = f"output_tts_{uuid.uuid4()}"
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"tts_{uuid.uuid4()}.wav")
        
        if voice_id:
            voice_sample = os.path.join(VOICE_STORAGE_PATH, f"{voice_id}.wav")
            if not os.path.exists(voice_sample):
                raise HTTPException(status_code=404, detail="Voice sample not found")
            final_audio = clone_voice_to_audio(text, voice_sample, output_path)
        else:
            final_audio = text_to_intermediate_audio(text, "tts_temp", output_dir)
        
        if not final_audio:
            raise HTTPException(status_code=500, detail="Failed to generate audio")
            
        return FileResponse(final_audio, media_type="audio/wav", filename=os.path.basename(final_audio))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/voices")
async def list_voices():
    try:
        voices = [f.split('.')[0] for f in os.listdir(VOICE_STORAGE_PATH) if f.endswith('.wav')]
        return {"voices": voices}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing voices: {str(e)}")

@app.delete("/voices/{voice_id}")
async def delete_voice(voice_id: str):
    try:
        voice_path = os.path.join(VOICE_STORAGE_PATH, f"{voice_id}.wav")
        if not os.path.exists(voice_path):
            raise HTTPException(status_code=404, detail="Voice sample not found")
        
        os.remove(voice_path)
        return {"message": f"Voice {voice_id} deleted successfully"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting voice: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)