from flask import Flask

from config import Config

from .extensions import db
from .extensions import migrate
from .extensions import login_manager

from .models import User


def create_app():

    app = Flask(__name__)

    app.config.from_object(Config)

    # ========================================================
    # DATABASE
    # ========================================================

    db.init_app(app)

    # Flask-Migrate is kept initialized for future use.
    # We are not relying on migrations right now because
    # the migrations/env.py file is missing.

    migrate.init_app(
        app,
        db
    )

    # ========================================================
    # LOGIN
    # ========================================================

    login_manager.init_app(app)

    login_manager.login_view = "login"

    @login_manager.user_loader
    def load_user(user_id):

        return User.query.get(
            int(user_id)
        )

    # ========================================================
    # CREATE NEW DATABASE TABLES
    # ========================================================

    with app.app_context():

        db.create_all()

    # ========================================================
    # ROUTES
    # ========================================================

    from .routes import register_routes

    register_routes(app)

    from .api_routes import api
    app.register_blueprint(api)

    return app