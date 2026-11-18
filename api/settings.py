import os
import secrets

from dotenv import load_dotenv

load_dotenv()
env = os.getenv


class Cfg:
    db_url = env("DB_URL")
    db_server = env("DB_SERVER", r"(localdb)\MSSQLLocalDB")
    db_name = env("DB_NAME", "GateAI")
    db_driver = env("DB_DRIVER", "ODBC Driver 17 for SQL Server")
    db_user = env("DB_USER")
    db_pass = env("DB_PASSWORD")
    secret = env("API_SECRET") or secrets.token_urlsafe(32)
    secret_set = bool(env("API_SECRET"))
    ingest_key = env("INGEST_KEY")
    token_min = int(env("TOKEN_MINUTES", "480"))
    cooldown = int(env("ALERT_COOLDOWN_S", "30"))
    cors = [o.strip() for o in env("CORS_ORIGINS", "").split(",") if o.strip()]
    media_dir = env("OUTPUT_DIR", "output")


cfg = Cfg()
