
import uuid
import time

from flask_login import UserMixin

from .extensions import db


# ============================================================
# ROLES
# ============================================================

roles_users = db.Table(
    "roles_users",

    db.Column(
        "user_id",
        db.Integer,
        db.ForeignKey("user.id"),
        primary_key=True
    ),

    db.Column(
        "role_id",
        db.Integer,
        db.ForeignKey("role.id"),
        primary_key=True
    )
)


class Role(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    name = db.Column(
        db.String(80),
        unique=True
    )

    description = db.Column(
        db.String(255)
    )


# ============================================================
# USER
# ============================================================

class User(db.Model, UserMixin):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    fs_uniquifier = db.Column(
        db.String(64),
        unique=True,
        nullable=False,
        default=lambda: uuid.uuid4().hex
    )

    email = db.Column(
        db.String(255),
        unique=True,
        nullable=False
    )

    username = db.Column(
        db.String(100),
        unique=True,
        nullable=False
    )

    password = db.Column(
        db.String(255),
        nullable=False
    )

    active = db.Column(
        db.Boolean,
        default=True
    )

    roles = db.relationship(
        "Role",
        secondary=roles_users,
        backref=db.backref(
            "users",
            lazy="dynamic"
        )
    )

    # --------------------------------------------------------
    # USER -> SEMESTERS
    # --------------------------------------------------------

    semesters = db.relationship(
        "Semester",
        backref="user",
        lazy=True,
        cascade="all, delete-orphan"
    )


# ============================================================
# API TOKEN
# ============================================================

class APIToken(db.Model):

    __tablename__ = "api_token"

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id"),
        nullable=False,
        index=True
    )

    token_hash = db.Column(
        db.String(64),
        unique=True,
        nullable=False,
        index=True
    )

    name = db.Column(
        db.String(100),
        nullable=False,
        default="Postman"
    )

    created_at = db.Column(
        db.Integer,
        nullable=False,
        default=lambda: int(time.time())
    )

    expires_at = db.Column(
        db.Integer,
        nullable=False
    )

    revoked_at = db.Column(
        db.Integer,
        nullable=True
    )


# ============================================================
# SEMESTER
# ============================================================

class Semester(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    name = db.Column(
        db.String(100),
        nullable=False
    )

    user_id = db.Column(
        db.Integer,
        db.ForeignKey("user.id"),
        nullable=False
    )

    # --------------------------------------------------------
    # SEMESTER -> SUBJECTS
    # --------------------------------------------------------

    subjects = db.relationship(
        "Subject",
        backref="semester",
        lazy=True,
        cascade="all, delete-orphan"
    )


# ============================================================
# SUBJECT
# ============================================================

class Subject(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    name = db.Column(
        db.String(200),
        nullable=False
    )

    semester_id = db.Column(
        db.Integer,
        db.ForeignKey("semester.id"),
        nullable=False
    )

    # --------------------------------------------------------
    # SUBJECT -> DOCUMENTS
    # --------------------------------------------------------

    documents = db.relationship(
        "Document",
        backref="subject",
        lazy=True,
        cascade="all, delete-orphan"
    )


# ============================================================
# DOCUMENT / MODULE
# ============================================================

class Document(db.Model):

    id = db.Column(
        db.Integer,
        primary_key=True
    )

    name = db.Column(
        db.String(255),
        nullable=False
    )

    filename = db.Column(
        db.String(255),
        nullable=False
    )

    file_path = db.Column(
        db.String(500),
        nullable=False
    )

    subject_id = db.Column(
        db.Integer,
        db.ForeignKey("subject.id"),
        nullable=False
    )
