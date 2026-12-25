
from flask import Blueprint, jsonify, request, g
from flask_login import current_user
from functools import wraps
import os
import hmac

from .models import User, Semester, Subject, Document


api = Blueprint("api", __name__, url_prefix="/api/v1")


# --------------------------------------------------
# API AUTHENTICATION
# --------------------------------------------------

def api_login_required(function):
    @wraps(function)
    def wrapper(*args, **kwargs):

        # Allow normal website login
        if current_user.is_authenticated:
            g.api_user = current_user
            return function(*args, **kwargs)

        # Read Postman headers
        api_key = request.headers.get("X-API-Key", "").strip()
        user_email = request.headers.get("X-User-Email", "").strip()

        expected_key = os.environ.get("CLASSDOCK_API_KEY", "").strip()

        # Check server API key configuration
        if not expected_key:
            return jsonify({
                "success": False,
                "error": "API key is not configured on the server.",
                "status": 500
            }), 500

        # Check API key
        if not api_key or not hmac.compare_digest(
            api_key, expected_key
        ):
            return jsonify({
                "success": False,
                "error": "API key is missing or incorrect.",
                "status": 401
            }), 401

        # Check email
        if not user_email:
            return jsonify({
                "success": False,
                "error": "X-User-Email header is missing.",
                "status": 400
            }), 400

        # Find user without assuming email capitalization
        user = User.query.filter(
            User.email.ilike(user_email)
        ).first()

        if not user:
            return jsonify({
                "success": False,
                "error": "No ClassDock account found with this email.",
                "status": 401
            }), 401

        # Check account status
        if not user.active:
            return jsonify({
                "success": False,
                "error": "This ClassDock account is inactive.",
                "status": 403
            }), 403

        g.api_user = user
        return function(*args, **kwargs)

    return wrapper


def get_api_user():
    return g.api_user


# --------------------------------------------------
# ID VALIDATION
# --------------------------------------------------

def validate_id(parameter_name):

    value = request.args.get(parameter_name)

    if value is None:
        return None, None

    if not value.isdigit() or int(value) <= 0:
        return None, (
            jsonify({
                "success": False,
                "error": f"{parameter_name} must be a positive integer.",
                "status": 400
            }),
            400
        )

    return int(value), None


# --------------------------------------------------
# PUBLIC ENDPOINTS
# --------------------------------------------------

@api.route("/health", methods=["GET"])
def health():

    return jsonify({
        "success": True,
        "message": "ClassDock API is running.",
        "status": "healthy"
    }), 200


@api.route("/info", methods=["GET"])
def info():

    return jsonify({
        "success": True,
        "application": "ClassDock",
        "description": "AI Study Companion for Engineering Students",
        "api_version": "v1"
    }), 200


@api.route("/version", methods=["GET"])
def version():

    return jsonify({
        "success": True,
        "application": "ClassDock",
        "version": "1.0.0"
    }), 200


# --------------------------------------------------
# SEMESTERS ENDPOINT
# --------------------------------------------------

@api.route("/semesters", methods=["GET"])
@api_login_required
def get_semesters():

    user = get_api_user()

    semesters = Semester.query.filter_by(
        user_id=user.id
    ).all()

    data = []

    for semester in semesters:
        data.append({
            "id": semester.id,
            "name": semester.name
        })

    return jsonify({
        "success": True,
        "count": len(data),
        "semesters": data
    }), 200


# --------------------------------------------------
# SUBJECTS ENDPOINT
# --------------------------------------------------

@api.route("/subjects", methods=["GET"])
@api_login_required
def get_subjects():

    user = get_api_user()

    semester_id, error = validate_id("semester_id")

    if error:
        return error

    query = Subject.query.join(Semester).filter(
        Semester.user_id == user.id
    )

    if semester_id is not None:
        query = query.filter(
            Subject.semester_id == semester_id
        )

    subjects = query.all()

    data = []

    for subject in subjects:
        data.append({
            "id": subject.id,
            "name": subject.name,
            "semester_id": subject.semester_id
        })

    return jsonify({
        "success": True,
        "count": len(data),
        "subjects": data
    }), 200


# --------------------------------------------------
# DOCUMENTS ENDPOINT
# --------------------------------------------------

@api.route("/documents", methods=["GET"])
@api_login_required
def get_documents():

    user = get_api_user()

    subject_id, error = validate_id("subject_id")

    if error:
        return error

    query = Document.query.join(Subject).join(
        Semester,
        Subject.semester_id == Semester.id
    ).filter(
        Semester.user_id == user.id
    )

    if subject_id is not None:
        query = query.filter(
            Document.subject_id == subject_id
        )

    documents = query.all()

    data = []

    for document in documents:
        data.append({
            "id": document.id,
            "name": document.name,
            "filename": document.filename,
            "subject_id": document.subject_id
        })

    return jsonify({
        "success": True,
        "count": len(data),
        "documents": data
    }), 200
