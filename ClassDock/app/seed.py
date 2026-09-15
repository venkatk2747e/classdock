from flask_security import SQLAlchemyUserDatastore

from .extensions import db
from .models import User, Role

user_datastore = SQLAlchemyUserDatastore(
    db,
    User,
    Role
)

def seed_database():
    if not user_datastore.find_role("admin"):
        user_datastore.create_role(
            name = "admin",
            description = "Administrator"
        )
    if not user_datastore.find_role("user"):
        user_datastore.create_role(
            name = "user",
            description = "Normal User"
        )
    db.session.commit()
