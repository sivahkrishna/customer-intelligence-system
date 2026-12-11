"""Smoke test: connect, list tables, and prove the constraints work.
Everything is rolled back, so no data is left behind."""

from sqlalchemy import func, inspect, select, text
from sqlalchemy.exc import IntegrityError

from backend.app.database.connection import SessionLocal, engine
from backend.app.models import CustomerSegment, Dataset, User


def main() -> None:
    with engine.connect() as connection:
        print("Server:", connection.execute(text("SELECT version()")).scalar())

    print("Tables:", sorted(inspect(engine).get_table_names()))

    with SessionLocal() as session:
        user = User(
            username="demo",
            email="demo@example.com",
            hashed_password="placeholder-not-a-real-hash",
        )
        user.datasets.append(Dataset(
            dataset_name="telco_churn",
            file_path="storage/uploads/telco_churn.csv",
            file_type="csv",
            row_count=7043,
            column_count=21,
            id_column="customerID",
            target_column="Churn",
        ))
        session.add(user)
        session.flush()  # send the INSERTs now (still inside the transaction)

        dataset = user.datasets[0]
        print(f"\nInserted user id={user.id} and dataset id={dataset.id}")
        print("Default status:", repr(dataset.upload_status))
        print("created_at set by the database:", dataset.created_at)

        # Each bad insert runs in a SAVEPOINT, so one failure doesn't abort the rest
        try:
            with session.begin_nested():
                session.add(User(username="demo", email="other@example.com", hashed_password="x"))
        except IntegrityError as error:
            print("\nDuplicate username rejected:", type(error.orig).__name__)

        try:
            with session.begin_nested():
                session.add(CustomerSegment(
                    dataset_id=999999, customer_identifier="X", cluster_id=0, segment_name="Test",
                ))
        except IntegrityError as error:
            print("Row pointing to a missing dataset rejected:", type(error.orig).__name__)

        session.rollback()
        remaining = session.scalar(select(func.count()).select_from(User))
        print(f"\nRolled back. Users left in the database: {remaining}")


if __name__ == "__main__":
    main()