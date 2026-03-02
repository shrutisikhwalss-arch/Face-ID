# models.py
from flask_sqlalchemy import SQLAlchemy

# Initialize db here; do NOT import db from app.py
db = SQLAlchemy()

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100))
    image_path = db.Column(db.String(200))
    embedding = db.Column(db.Text)  # NEW FIELD

    def __repr__(self):
        return f"<User {self.name}>"