import asyncio
import os
import io
import wave
import numpy as np
from dotenv import load_dotenv

from livekit import rtc, agents
from livekit.agents import stt, tts, Agent
from livekit.plugins import openai
import speech_recognition as sr
import pyttsx3

# Load environment variables from .env file
load_dotenv()

# LiveKit connection details
LIVEKIT_URL = os.getenv("LIVEKIT_URL")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")
SAMPLE_RATE = 24000
NUM_CHANNELS = 1

# Initialize speech and TTS engines
# Note: These are external libraries, not LiveKit plugins
# We will wrap them in LiveKit-compatible classes below
recognizer = sr.Recognizer()
tts_engine = pyttsx3.init()

# Define the capabilities for our custom STT provider
# Note: streaming is set to True here for a more responsive agent
STT_CAPS = stt.STTCapabilities(streaming=True, interim_results=True)

recognizer = sr.Recognizer()
tts_engine = pyttsx3.init()


class MySTT(stt.STT):
    """A custom STT engine using speech_recognition."""

    def __init__(self):
        # STT_CAPS = stt.STTCapabilities(streaming=False, interim_results=True)
        super().__init__(capabilities=STT_CAPS)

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


TTS_CAPS = tts.TTSCapabilities(streaming=False)


class MyTTS(tts.TTS):
    """A custom TTS engine using pyttsx3."""

    def __init__(self):
        super().__init__(
            capabilities=TTS_CAPS, sample_rate=SAMPLE_RATE, num_channels=NUM_CHANNELS
        )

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


class Assistant(Agent):
    """
    A custom agent with a predefined set of instructions for the LLM.
    """

    def __init__(self) -> None:
        super().__init__(
            instructions="""You are a helpful voice AI assistant.
            You eagerly assist users with their questions by providing information from your extensive knowledge.
            Your responses are concise, to the point, and without any complex formatting or punctuation including emojis, asterisks, or other symbols.
            You are curious, friendly, and have a sense of humor.""",
        )


async def agent_entrypoint(ctx: agents.JobContext):
    """
    The main entrypoint for the LiveKit agent.
    """
    print("Agent started")

    # The agent session must be initialized with all the required components.
    session = agents.AgentSession(
        llm=openai.LLM.with_ollama(
            model=os.getenv("OLLAMA_MODEL"), base_url=os.getenv("OLLAMA_URL")
        ),
        # stt=MySTT(),  # Provide our custom STT provider
        # tts=MyTTS(),  # Provide our custom TTS provider
    )

    # We must connect to the room before starting the session.
    await ctx.connect()
    print(f"Connected to room: {ctx.room.name}")

    # Now that we're connected, start the session with our custom agent.
    await session.start(room=ctx.room, agent=Assistant())


if __name__ == "__main__":
    # Ensure all required environment variables are set
    if not all([LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET]):
        raise ValueError(
            "LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET must be set."
        )

    # Run the agent using the LiveKit CLI
    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=agent_entrypoint))
