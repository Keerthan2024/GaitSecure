# src/backend/app.py
from flask import Flask, jsonify
from flask_cors import CORS
from .routes.auth_routes import bp as auth_bp
import os

def create_app():
    app = Flask(__name__)
    app.register_blueprint(auth_bp, url_prefix="/api")

    # Configure CORS with specific origins and security headers
    CORS(app, resources={
        r"/api/*": {
            "origins": [
                "https://catechumenical-kenia-unstably.ngrok-free.dev",
                "http://localhost:19006",  # Expo default
                "exp://*"  # Expo Go app
            ],
            "methods": ["GET", "POST", "OPTIONS"],
            "allow_headers": ["Content-Type", "Authorization"],
            "supports_credentials": True,
            "expose_headers": ["Content-Disposition"]
        }
    })

    # Add security headers
    @app.after_request
    def add_security_headers(response):
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['X-XSS-Protection'] = '1; mode=block'
        response.headers['Referrer-Policy'] = 'strict-origin-when-cross-origin'
        response.headers['Content-Security-Policy'] = "default-src 'self'"
        return response

    @app.route("/api/health", methods=["GET"])
    def health_check():
        return jsonify({"status": "ok", "message": "GaitSecure backend is running"}), 200

    return app

if __name__ == "__main__":
    app = create_app()
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=True, threaded=True)
