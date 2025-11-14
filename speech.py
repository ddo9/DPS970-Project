import speech_recognition as sr
import whisper
import tempfile
import os

# whisper model size (tiny/small/base/medium/large)
model = whisper.load_model("tiny")

def transcribe_audio():
    recognizer = sr.Recognizer()

    with sr.Microphone() as mic:
        print("Listening...")
        audio = recognizer.listen(mic)

    # save to temporary WAV file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_audio:
        temp_path = temp_audio.name
        with open(temp_path, "wb") as f:
            f.write(audio.get_wav_data())

    # transcribe using Whisper
    print("Transcribing...")
    result = model.transcribe(temp_path)
    text = result["text"]

    # clean up temporary file
    os.remove(temp_path)

    return text

# test loop
while True:
    text = transcribe_audio()
    print("You said:", text)
