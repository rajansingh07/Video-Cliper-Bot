"""Database setup and migration helper."""
import asyncio
from backend.logger import logger
from database.repository import DatabaseManager

async def init_database():
    """Initializes database schema."""
    db_mgr = DatabaseManager()
    await db_mgr.init_db()
    await db_mgr.close()
    logger.info("Schema migrations / table setup completed.")

if __name__ == "__main__":
    asyncio.run(init_database())

