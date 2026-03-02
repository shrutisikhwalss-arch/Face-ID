# app.py
from flask import Flask, request, redirect, url_for, render_template
from models import db, User  # import db and User
import os
from deepface import DeepFace
import json
import numpy as np

# Initialize Flask app
app = Flask(__name__)

# Database configuration
app.config["SQLALCHEMY_DATABASE_URI"] = "sqlite:///database.db"
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False

# Initialize database with app
db.init_app(app)

# Home route
@app.route("/")
def home():
    return render_template("index.html")


# Register new user
@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        name = request.form.get("name")
        image = request.files.get("image")

        if name and image:
            upload_folder = os.path.join("static", "uploads")
            os.makedirs(upload_folder, exist_ok=True)

            image_path = os.path.join(upload_folder, image.filename)
            image.save(image_path)

            # Generate face embedding
            embedding = DeepFace.represent(
                img_path=image_path,
                model_name="Facenet",
                enforce_detection=False
            )
            embedding_vector = embedding[0]["embedding"]

            # Save user to database
            new_user = User(
                name=name,
                image_path=image_path,
                embedding=json.dumps(embedding_vector)
            )
            db.session.add(new_user)
            db.session.commit()

            return redirect(url_for("home"))

    return render_template("register.html")


# Recognize face
@app.route("/recognize", methods=["GET", "POST"])
def recognize():
    if request.method == "POST":
        image = request.files.get("image")

        if image:
            # Ensure upload folder exists
            upload_folder = os.path.join("static", "uploads")
            os.makedirs(upload_folder, exist_ok=True)

            # Save uploaded image
            image_path = os.path.join(upload_folder, image.filename)
            image.save(image_path)

            # Extract embedding from uploaded image
            embedding = DeepFace.represent(
                img_path=image_path,
                model_name="Facenet",
                enforce_detection=False
            )
            uploaded_embedding = embedding[0]["embedding"]

            # Get all users from DB
            users = User.query.all()

            best_match = None
            smallest_distance = float("inf")

            for user in users:
                # Skip users without embeddings
                if not user.embedding:
                    continue

                stored_embedding = json.loads(user.embedding)

                # Compute Euclidean distance (cosine or norm)
                distance = np.linalg.norm(
                    np.array(uploaded_embedding) - np.array(stored_embedding)
                )

                if distance < smallest_distance:
                    smallest_distance = distance
                    best_match = user

            # Threshold for recognition (adjust as needed)
            if best_match and smallest_distance < 10:
                result = f"Recognized: {best_match.name}"
            else:
                result = "Unknown Person"

            return render_template("result.html", result=result)

    return render_template("recognize.html")


if __name__ == "__main__":
    # Create tables if they don't exist
    with app.app_context():
        db.create_all()
    app.run(debug=True)