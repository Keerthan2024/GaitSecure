from flask_sqlalchemy import SQLAlchemy
import os
from pathlib import Path

# Ensure the database directory exists
db_dir = Path('../../database')
db_dir.mkdir(parents=True, exist_ok=True)

# Initialize SQLAlchemy
db = SQLAlchemy()

class User(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    created_at = db.Column(db.DateTime, server_default=db.func.now())
    updated_at = db.Column(db.DateTime, server_default=db.func.now(), onupdate=db.func.now())

class GaitTemplate(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    sensor_template = db.Column(db.Text, nullable=False)  # JSON string of sensor template
    video_template = db.Column(db.Text, nullable=False)   # JSON string of video template
    created_at = db.Column(db.DateTime, server_default=db.func.now())

def init_db(app):
    with app.app_context():
        db.create_all()
        print("Database tables created successfully.")

if __name__ == '__main__':
    from app import app
    db.init_app(app)
    init_db(app)
