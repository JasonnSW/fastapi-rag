from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    GEMINI_API_KEY: str

    GEMINI_MODEL: str = "gemini-2.5-flash"

    EMBEDDING_MODEL: str = "gemini-embedding-001"

    PORT: int = 8000

    class Config:
        env_file = ".env"


settings = Settings()
