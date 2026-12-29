
from flask import Blueprint, jsonify, request, g, current_app
from flask_login import current_user
from functools import wraps
from werkzeug.security import check_password_hash
from werkzeug.utils import secure_filename

import hashlib
import secrets
import time
import os
import uuid
import pickle
import shutil

import fitz
import faiss
import numpy as np

from sentence_transformers import SentenceTransformer

from .models import (
    User,
    APIToken,
    Semester,
    Subject,
    Document
)

from .extensions import db


api = Blueprint("api", __name__, url_prefix="/api/v1")


# ============================================================
# AI CONFIGURATION
# ============================================================

# Use the same embedding model as the existing website.
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")


# ============================================================
# API AUTHENTICATION
# ============================================================

def api_login_required(function):

    @wraps(function)
    def wrapper(*args, **kwargs):

        if current_user.is_authenticated:
            g.api_user = current_user
            g.api_token = None
            return function(*args, **kwargs)

        authorization = request.headers.get(
            "Authorization", ""
        ).strip()

        scheme, separator, raw_token = authorization.partition(" ")

        if not separator or scheme.lower() != "bearer" or not raw_token.strip():
            return jsonify({
                "success": False,
                "error": "A valid Bearer token is required.",
                "status": 401
            }), 401

        raw_token = raw_token.strip()

        token_hash = hashlib.sha256(
            raw_token.encode("utf-8")
        ).hexdigest()

        token_record = APIToken.query.filter_by(
            token_hash=token_hash
        ).first()

        if not token_record:
            return jsonify({
                "success": False,
                "error": "Invalid API token.",
                "status": 401
            }), 401

        if token_record.revoked_at is not None:
            return jsonify({
                "success": False,
                "error": "This API token has been revoked.",
                "status": 401
            }), 401

        if token_record.expires_at <= int(time.time()):
            return jsonify({
                "success": False,
                "error": "This API token has expired.",
                "status": 401
            }), 401

        user = db.session.get(User, token_record.user_id)

        if not user:
            return jsonify({
                "success": False,
                "error": "The account associated with this token no longer exists.",
                "status": 401
            }), 401

        if not user.active:
            return jsonify({
                "success": False,
                "error": "This ClassDock account is inactive.",
                "status": 403
            }), 403

        g.api_user = user
        g.api_token = token_record

        return function(*args, **kwargs)

    return wrapper


def get_api_user():
    return g.api_user


# ============================================================
# TOKEN GENERATION
# ============================================================

@api.route("/auth/token", methods=["POST"])
def create_token():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return jsonify({
            "success": False,
            "error": "Request body must contain valid JSON.",
            "status": 400
        }), 400

    email = data.get("email")
    password = data.get("password")
    token_name = data.get("name", "Postman")

    if not isinstance(email, str) or not isinstance(password, str):
        return jsonify({
            "success": False,
            "error": "Email and password are required.",
            "status": 400
        }), 400

    email = email.strip()

    if not isinstance(token_name, str):
        return jsonify({
            "success": False,
            "error": "Token name must be text.",
            "status": 400
        }), 400

    token_name = token_name.strip() or "Postman"

    if not email or not password:
        return jsonify({
            "success": False,
            "error": "Email and password cannot be empty.",
            "status": 400
        }), 400

    if len(token_name) > 100:
        return jsonify({
            "success": False,
            "error": "Token name cannot exceed 100 characters.",
            "status": 400
        }), 400

    user = User.query.filter(
        User.email.ilike(email)
    ).first()

    if not user or not check_password_hash(user.password, password):
        return jsonify({
            "success": False,
            "error": "Invalid email or password.",
            "status": 401
        }), 401

    if not user.active:
        return jsonify({
            "success": False,
            "error": "This ClassDock account is inactive.",
            "status": 403
        }), 403

    raw_token = "cdk_" + secrets.token_urlsafe(32)

    token_hash = hashlib.sha256(
        raw_token.encode("utf-8")
    ).hexdigest()

    current_time = int(time.time())
    expires_at = current_time + (30 * 24 * 60 * 60)

    token_record = APIToken(
        user_id=user.id,
        token_hash=token_hash,
        name=token_name,
        created_at=current_time,
        expires_at=expires_at
    )

    try:
        db.session.add(token_record)
        db.session.commit()

    except Exception:
        db.session.rollback()

        return jsonify({
            "success": False,
            "error": "Could not create API token.",
            "status": 500
        }), 500

    return jsonify({
        "success": True,
        "message": "API token created successfully.",
        "access_token": raw_token,
        "token_type": "Bearer",
        "expires_in": 2592000,
        "expires_at": expires_at,
        "user": {
            "id": user.id,
            "email": user.email,
            "username": user.username
        }
    }), 201


# ============================================================
# TOKEN REVOCATION
# ============================================================

@api.route("/auth/revoke", methods=["POST"])
@api_login_required
def revoke_token():

    token_record = g.api_token

    if token_record is None:
        return jsonify({
            "success": False,
            "error": "Use a Bearer API token to revoke that token.",
            "status": 400
        }), 400

    token_record.revoked_at = int(time.time())

    try:
        db.session.commit()

    except Exception:
        db.session.rollback()

        return jsonify({
            "success": False,
            "error": "Could not revoke API token.",
            "status": 500
        }), 500

    return jsonify({
        "success": True,
        "message": "API token revoked successfully."
    }), 200


# ============================================================
# ID VALIDATION
# ============================================================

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


# ============================================================
# JSON BODY VALIDATION
# ============================================================

def get_json_body():

    data = request.get_json(silent=True)

    if not isinstance(data, dict):
        return None, (
            jsonify({
                "success": False,
                "error": "Request body must contain valid JSON.",
                "status": 400
            }),
            400
        )

    return data, None


# ============================================================
# PUBLIC ENDPOINTS
# ============================================================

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


# ============================================================
# SEMESTERS - GET
# ============================================================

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


# ============================================================
# SEMESTERS - POST
# ============================================================

@api.route("/semesters", methods=["POST"])
@api_login_required
def create_semester():

    user = get_api_user()

    data, error = get_json_body()

    if error:
        return error

    name = data.get("name")

    if not isinstance(name, str) or not name.strip():
        return jsonify({
            "success": False,
            "error": "Semester name is required.",
            "status": 400
        }), 400

    name = name.strip()

    if len(name) > 100:
        return jsonify({
            "success": False,
            "error": "Semester name cannot exceed 100 characters.",
            "status": 400
        }), 400

    semester = Semester(
        name=name,
        user_id=user.id
    )

    try:
        db.session.add(semester)
        db.session.commit()

    except Exception:
        db.session.rollback()

        return jsonify({
            "success": False,
            "error": "Could not create semester.",
            "status": 500
        }), 500

    return jsonify({
        "success": True,
        "message": "Semester created successfully.",
        "semester": {
            "id": semester.id,
            "name": semester.name
        }
    }), 201


# ============================================================
# SUBJECTS - GET
# ============================================================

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


# ============================================================
# SUBJECTS - POST
# ============================================================

@api.route("/subjects", methods=["POST"])
@api_login_required
def create_subject():

    user = get_api_user()

    data, error = get_json_body()

    if error:
        return error

    name = data.get("name")
    semester_id = data.get("semester_id")

    if not isinstance(name, str) or not name.strip():
        return jsonify({
            "success": False,
            "error": "Subject name is required.",
            "status": 400
        }), 400

    if (
        isinstance(semester_id, bool)
        or not isinstance(semester_id, int)
        or semester_id <= 0
    ):
        return jsonify({
            "success": False,
            "error": "A valid positive integer semester_id is required.",
            "status": 400
        }), 400

    name = name.strip()

    if len(name) > 200:
        return jsonify({
            "success": False,
            "error": "Subject name cannot exceed 200 characters.",
            "status": 400
        }), 400

    semester = Semester.query.filter_by(
        id=semester_id,
        user_id=user.id
    ).first()

    if not semester:
        return jsonify({
            "success": False,
            "error": "Semester not found in your account.",
            "status": 404
        }), 404

    subject = Subject(
        name=name,
        semester_id=semester.id
    )

    try:
        db.session.add(subject)
        db.session.commit()

    except Exception:
        db.session.rollback()

        return jsonify({
            "success": False,
            "error": "Could not create subject.",
            "status": 500
        }), 500

    return jsonify({
        "success": True,
        "message": "Subject created successfully.",
        "subject": {
            "id": subject.id,
            "name": subject.name,
            "semester_id": subject.semester_id
        }
    }), 201


# ============================================================
# DOCUMENTS - GET
# ============================================================

@api.route("/documents", methods=["GET"])
@api_login_required
def get_documents():

    user = get_api_user()

    subject_id, error = validate_id("subject_id")

    if error:
        return error

    query = Document.query.join(
        Subject
    ).join(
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


# ============================================================
# DOCUMENTS - POST / PDF UPLOAD
# ============================================================

@api.route("/documents", methods=["POST"])
@api_login_required
def upload_document():

    user = get_api_user()

    # --------------------------------------------------------
    # 1. VALIDATE REQUEST AND READ FORM DATA
    # --------------------------------------------------------

    if request.mimetype != "multipart/form-data":
        return jsonify({
            "success": False,
            "error": "Upload must use multipart/form-data.",
            "received_content_type": request.content_type,
            "status": 400
        }), 400

    name = request.form.get("name", "").strip()
    subject_id = request.form.get("subject_id", "").strip()
    pdf_file = request.files.get("file")

    if not name:
        return jsonify({
            "success": False,
            "error": "Document name was not received by Flask.",
            "received_fields": list(request.form.keys()),
            "received_content_type": request.content_type,
            "status": 400
        }), 400

    if len(name) > 200:
        return jsonify({
            "success": False,
            "error": "Document name cannot exceed 200 characters.",
            "status": 400
        }), 400

    if not subject_id.isdigit() or int(subject_id) <= 0:
        return jsonify({
            "success": False,
            "error": "A valid positive integer subject_id is required.",
            "received_fields": list(request.form.keys()),
            "status": 400
        }), 400

    subject_id = int(subject_id)

    if not pdf_file or not pdf_file.filename:
        return jsonify({
            "success": False,
            "error": "Please provide a PDF file using the file field.",
            "received_files": list(request.files.keys()),
            "status": 400
        }), 400

    original_filename = secure_filename(pdf_file.filename)

    if not original_filename or not original_filename.lower().endswith(".pdf"):
        return jsonify({
            "success": False,
            "error": "Only valid PDF filenames are allowed.",
            "status": 400
        }), 400

    # --------------------------------------------------------
    # 2. VERIFY SUBJECT OWNERSHIP
    # --------------------------------------------------------

    subject = (
        Subject.query
        .join(Semester)
        .filter(
            Subject.id == subject_id,
            Semester.user_id == user.id
        )
        .first()
    )

    if not subject:
        return jsonify({
            "success": False,
            "error": "Subject not found in your account.",
            "status": 404
        }), 404

    # --------------------------------------------------------
    # 3. CREATE STORAGE PATHS
    # --------------------------------------------------------

    upload_folder = os.path.join(
        current_app.root_path,
        "uploads"
    )

    vector_folder = os.path.join(
        current_app.root_path,
        "vector_store"
    )

    os.makedirs(upload_folder, exist_ok=True)
    os.makedirs(vector_folder, exist_ok=True)

    stored_filename = uuid.uuid4().hex + "_" + original_filename

    file_path = os.path.join(
        upload_folder,
        stored_filename
    )

    document_vector_folder = None
    document = None

    try:
        # ----------------------------------------------------
        # 4. SAVE PDF
        # ----------------------------------------------------

        pdf_file.save(file_path)

        if not os.path.isfile(file_path) or os.path.getsize(file_path) == 0:
            raise ValueError("The uploaded PDF file is empty.")

        # ----------------------------------------------------
        # 5. EXTRACT PDF TEXT
        # ----------------------------------------------------

        full_text = ""

        try:
            with fitz.open(file_path) as pdf:
                if pdf.is_encrypted:
                    raise ValueError(
                        "Password-protected PDFs are not supported."
                    )

                for page in pdf:
                    full_text += page.get_text() + "\n"

        except ValueError:
            raise

        except Exception:
            raise ValueError("Could not read the uploaded PDF.")

        if not full_text.strip():
            raise ValueError(
                "This PDF does not contain readable text."
            )

        # ----------------------------------------------------
        # 6. CREATE DOCUMENT DATABASE RECORD
        # ----------------------------------------------------

        document = Document(
            name=name,
            filename=original_filename,
            file_path=file_path,
            subject_id=subject.id
        )

        db.session.add(document)
        db.session.flush()

        # ----------------------------------------------------
        # 7. CREATE DOCUMENT-SPECIFIC VECTOR FOLDER
        # ----------------------------------------------------

        document_vector_folder = os.path.join(
            vector_folder,
            str(document.id)
        )

        os.makedirs(document_vector_folder, exist_ok=True)

        # ----------------------------------------------------
        # 8. SPLIT PDF TEXT INTO CHUNKS
        # ----------------------------------------------------

        chunk_size = 1000
        overlap = 200
        chunks = []
        start = 0

        while start < len(full_text):
            end = start + chunk_size
            chunk = full_text[start:end].strip()

            if chunk:
                chunks.append(chunk)

            start += chunk_size - overlap

        if not chunks:
            raise ValueError(
                "Could not generate readable text chunks from this PDF."
            )

        # ----------------------------------------------------
        # 9. GENERATE EMBEDDINGS
        # ----------------------------------------------------

        embeddings = embedding_model.encode(chunks).astype("float32")

        if embeddings.ndim != 2 or embeddings.shape[0] == 0:
            raise ValueError(
                "Could not generate embeddings for this PDF."
            )

        # ----------------------------------------------------
        # 10. CREATE FAISS INDEX
        # ----------------------------------------------------

        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(embeddings)

        # ----------------------------------------------------
        # 11. SAVE FAISS INDEX AND CHUNKS
        # ----------------------------------------------------

        faiss.write_index(
            index,
            os.path.join(document_vector_folder, "index.faiss")
        )

        with open(
            os.path.join(document_vector_folder, "chunks.pkl"),
            "wb"
        ) as file:
            pickle.dump(chunks, file)

        # ----------------------------------------------------
        # 12. COMMIT DATABASE RECORD
        # ----------------------------------------------------

        db.session.commit()

        # ----------------------------------------------------
        # 13. SUCCESS RESPONSE
        # ----------------------------------------------------

        return jsonify({
            "success": True,
            "message": "PDF uploaded and processed successfully.",
            "document": {
                "id": document.id,
                "name": document.name,
                "filename": document.filename,
                "subject_id": document.subject_id
            },
            "processing": {
                "text_extracted": True,
                "chunks_created": len(chunks),
                "embeddings_generated": True,
                "faiss_index_created": True
            }
        }), 201

    except ValueError as error:
        db.session.rollback()

        if document_vector_folder and os.path.isdir(document_vector_folder):
            shutil.rmtree(document_vector_folder, ignore_errors=True)

        if os.path.isfile(file_path):
            os.remove(file_path)

        return jsonify({
            "success": False,
            "error": str(error),
            "status": 400
        }), 400

    except Exception:
        db.session.rollback()

        if document_vector_folder and os.path.isdir(document_vector_folder):
            shutil.rmtree(document_vector_folder, ignore_errors=True)

        if os.path.isfile(file_path):
            os.remove(file_path)

        current_app.logger.exception("API PDF upload failed.")

        return jsonify({
            "success": False,
            "error": "Document upload or processing failed. Check the Flask server log.",
            "status": 500
        }), 500


# ============================================================
# END OF API ROUTES
# ============================================================
