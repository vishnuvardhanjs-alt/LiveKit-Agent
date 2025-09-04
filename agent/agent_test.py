import asyncio
import os
from dotenv import load_dotenv
from livekit import rtc, agents
from livekit.agents import stt, tts, Agent
from livekit.plugins import openai
import speech_recognition as sr
import pyttsx3

load_dotenv()

LIVEKIT_URL = os.getenv("LIVEKIT_URL")
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")


recognizer = sr.Recognizer()
tts_engine = pyttsx3.init()


class Assistant(Agent):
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
    session = agents.AgentSession(
        llm=openai.LLM.with_ollama(
            model=os.getenv("OLLAMA_MODEL"), base_url=os.getenv("OLLAMA_URL")
        ),
        stt=openai.STT(
            streaming=True,
            interim_results=True
        ),
        tts=openai.TTS(),
    )

    await ctx.connect()
    print(f"Connected to room: {ctx.room.name}")

    await session.start(room=ctx.room, agent=Assistant())


if __name__ == "__main__":
    # Run the agent
    if not all([LIVEKIT_URL, LIVEKIT_API_KEY, LIVEKIT_API_SECRET]):
        raise ValueError(
            "LIVEKIT_URL, LIVEKIT_API_KEY, and LIVEKIT_API_SECRET must be set."
        )

    agents.cli.run_app(agents.WorkerOptions(entrypoint_fnc=agent_entrypoint))
