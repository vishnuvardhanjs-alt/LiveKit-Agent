from livekit import api
import asyncio
import os
from dotenv import load_dotenv

load_dotenv()

LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY", "your-api-key")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET", "your-api-secret")


async def generate_token(
    room_name: str, identity_name: str, participant_name: str
) -> str:
    """
    Generates a LiveKit access token for a participant.

    Args:
        room_name (str): The name of the room to join.
        participant_identity (str): The unique identity of the participant.
        participant_name (str): An optional display name for the participant.

    Returns:
        str: The signed JWT token.
    """
    # Create an AccessToken object with your API credentials.
    token = api.AccessToken(api_key=LIVEKIT_API_KEY, api_secret=LIVEKIT_API_SECRET)

    # Create a VideoGrant to define the participant's permissions.
    grant = api.VideoGrants(

        room_join=True,
        room=room_name,
        can_publish=False,
        can_subscribe=False,
        can_publish_data=True,
    )

    # Add the grant to the access token.
    token.with_grants(grant)
    token.with_identity(identity_name)

    # Sign the token to generate the JWT string.
    jwt_token = token.to_jwt()

    return jwt_token


async def main():
    """
    Example usage of the token generation function.
    """
    room_name = "my-first-room"
    identity = "user-12345"
    name = "Alice"

    try:
        # Generate the token.
        token = await generate_token(room_name, identity, name)
        print(f"Successfully generated token: {token}")
        # This token can now be sent to your client-side application.
    except Exception as e:
        print(f"Error generating token: {e}")


if __name__ == "__main__":
    asyncio.run(main())
