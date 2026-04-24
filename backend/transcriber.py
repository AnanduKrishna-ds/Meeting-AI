import whisper 
import os 
import tempfile

def  transcribe_audio(audio_bytes:bytes, filename:str) -> str:

    ext = os.path.splitext(filename)[1]

    with tempfile.NamedTemporaryFile(delete=False,suffix=".mp3") as tmp:  # uploaded files are loaded as bytes and whisper can't read them so we need to save it temporarily in the disc 
        tmp.write(audio_bytes)  # write the audio file into temp file 
        tmp_path=tmp.name       # the temp file path 
    
    model=whisper.load_model("base")
    result=model.transcribe(tmp_path)
    os.remove(tmp_path)

    return result["text"]
