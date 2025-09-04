import asyncio
import os
from dotenv import load_dotenv
import speech_recognition as sr
import pyttsx3
from livekit import rtc, agents
from livekit.agents import stt, tts
from livekit.plugins import openai

# Load environment variables from .env file
load_dotenv()

# LiveKit connection details from environment variables
LIVEKIT_URL = os.getenv("LIVEKIT_URL")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")

# Initialize the speech recognizer and text-to-speech engine
recognizer = sr.Recognizer()
tts_engine = pyttsx3.init()


class MySTT(stt.STT):
    """A custom STT engine using speech_recognition."""

    def __init__(self):
        STT_CAPS = stt.STTCapabilities(streaming=False, interim_results=True)
        super().__init__(STT_CAPS)

    async def _recognize_impl(self, buffer: rtc.AudioFrame) -> stt.SpeechEvent:
        """Recognize speech from an audio buffer."""
        audio_data = sr.AudioData(
            buffer.data, buffer.sample_rate, buffer.num_channels * 2
        )
        try:
            text = recognizer.recognize_whisper(audio_data, language="english")
            return stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT,
                alternatives=[stt.SpeechData(text=text, language="english")],
            )
        except sr.UnknownValueError:
            return stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT, alternatives=[]
            )
        except sr.RequestError as e:
            print(f"STT request error: {e}")
            return stt.SpeechEvent(
                type=stt.SpeechEventType.FINAL_TRANSCRIPT, alternatives=[]
            )


class MyTTS(tts.TTS):
    """A custom TTS engine using pyttsx3."""

    def __init__(self):
        TTS_CAPS = tts.TTSCapabilities(streaming=False)
        super().__init__(TTS_CAPS)

    def synthesize(self, text: str) -> tts.SynthesizedAudio:
        """Synthesize speech from text."""
        # This is a simplified example. In a real application,
        # you would convert the pyttsx3 output to an audio frame.
        # For this example, we'll just print and not produce audio back to the room.
        print(f"Synthesizing speech for: {text}")
        loop = asyncio.get_event_loop()
        loop.run_in_executor(None, lambda: tts_engine.say(text))
        loop.run_in_executor(None, lambda: tts_engine.runAndWait())
        # Since pyttsx3 plays audio directly, we don't have audio data to return.
        # In a real scenario, you'd capture this audio.
        # Returning an empty frame for demonstration purposes.
        return tts.SynthesizedAudio(text=text, frame=rtc.AudioFrame.silent(48000, 1))


async def agent_entrypoint(ctx: agents.JobContext):
    """
    The main entrypoint for the LiveKit agent.
    """
    print("Agent started")

    # Connect to the LiveKit room
    await ctx.connect()
    print(f"Connected to room: {ctx.room.name}")

    # Initialize AgentSession with custom STT and TTS
    session = agents.AgentSession(
        llm=openai.LLM.with_ollama(
            model=os.getenv("OLLAMA_MODEL"), base_url=os.getenv("OLLAMA_URL")
        )
        # stt=MySTT(),
        # tts=MyTTS(),
    )

    # Start the session
    # This will automatically handle incoming audio and process it
    await session.start(ctx.room)

    # You can also make the agent speak programmatically
    # await session.say("Hello, I am now connected.")


if __name__ == "__main__":
    # Run the agent
    if not all([LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET]):
        raise ValueError(
            "LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET must be set."
        )

    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=agent_entrypoint))
