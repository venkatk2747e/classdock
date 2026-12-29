
from app import create_app
from app.extensions import db
from app.models import User, APIToken

# Create the Flask application
app = create_app()

USER_ID = 2

with app.app_context():

    try:
        # Find only the unwanted account
        user = db.session.get(User, USER_ID)

        if user is None:
            print("Account ID 2 does not exist.")
        else:
            print("Account selected for deletion:")
            print("User ID:", user.id)
            print("Username:", user.username)
            print("Email:", user.email)

            confirmation = input(
                "\nType DELETE 2 to permanently delete this account: "
            )

            if confirmation == "DELETE 2":

                # Delete this user's API tokens first
                APIToken.query.filter_by(
                    user_id=USER_ID
                ).delete(synchronize_session=False)

                # Delete the user.
                # SQLAlchemy cascades deletion to semesters,
                # subjects, and documents.
                db.session.delete(user)

                db.session.commit()

                print("\nAccount ID 2 deleted successfully.")
                print("Its API tokens and linked database records were deleted.")

            else:
                print("\nDeletion cancelled.")

    except Exception as error:
        db.session.rollback()
        print("\nDeletion failed:", error)
