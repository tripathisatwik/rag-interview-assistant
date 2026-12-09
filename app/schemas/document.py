from datetime import datetime
from pydantic import BaseModel, ConfigDict

class DocumentResponse(BaseModel):
    id: str
    filename: str
    file_type: str
    file_size: int
    chunking_strategy: str
    total_chunks: int
    status: str
    created_at: datetime
    model_config = ConfigDict(from_attributes=True)