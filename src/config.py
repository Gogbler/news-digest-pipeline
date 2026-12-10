from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    llm_model: str = "gpt-4o-mini"

    database_path: str = "data/digest.db"
    output_dir: str = "output"
    max_items_per_source: int = 15
    dedup_similarity_threshold: float = 0.55


settings = Settings()
