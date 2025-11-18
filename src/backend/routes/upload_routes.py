from flask import Blueprint, request, jsonify
from werkzeug.utils import secure_filename
import os
from ..utils.database import db
from ..models import GaitTemplate
import json

# Create blueprint
upload_bp = Blueprint('upload', __name__)

# Ensure upload directories exist
UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), '..', '..', 'dataset', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {'csv', 'mp4', 'json'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@upload_bp.route('/sensor', methods=['POST'])
def upload_sensor_data():
    if 'file' not in request.files:
        return jsonify({'message': 'No file part'}), 400
        
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'message': 'No selected file'}), 400
        
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, 'sensor', filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        file.save(filepath)
        
        # Here you would process the sensor data and extract features
        # For now, we'll just save the file path
        
        return jsonify({'message': 'Sensor data uploaded successfully', 'filepath': filepath}), 200
        
    return jsonify({'message': 'File type not allowed'}), 400

@upload_bp.route('/video', methods=['POST'])
def upload_video_data():
    if 'file' not in request.files:
        return jsonify({'message': 'No file part'}), 400
        
    file = request.files['file']
    
    if file.filename == '':
        return jsonify({'message': 'No selected file'}), 400
        
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        filepath = os.path.join(UPLOAD_FOLDER, 'video', filename)
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        file.save(filepath)
        
        # Here you would process the video data and extract features
        # For now, we'll just save the file path
        
        return jsonify({'message': 'Video data uploaded successfully', 'filepath': filepath}), 200
        
    return jsonify({'message': 'File type not allowed'}), 400

@upload_bp.route('/gait-template', methods=['POST'])
def save_gait_template():
    data = request.get_json()
    
    if not data or 'user_id' not in data or 'sensor_template' not in data or 'video_template' not in data:
        return jsonify({'message': 'Missing required fields'}), 400
        
    try:
        new_template = GaitTemplate(
            user_id=data['user_id'],
            sensor_template=json.dumps(data['sensor_template']),
            video_template=json.dumps(data['video_template'])
        )
        
        db.session.add(new_template)
        db.session.commit()
        
        return jsonify({'message': 'Gait template saved successfully'}), 201
        
    except Exception as e:
        return jsonify({'message': str(e)}), 500
