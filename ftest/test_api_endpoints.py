# test hello_world_api.py
from fastapi.testclient import TestClient
from .main import app
from PIL import Image
import numpy as np


client = TestClient(app)

test_image_path = "test/data/4.png"

def test_health():
    response = client.get("/health")
    assert response.status_code == 200

def test_prediction():
    image_file = {"image_file": open(test_image_path, "rb")}
    response = client.post("/prediction", files=image_file)
    assert response.status_code == 200
    assert response.json() != []
    