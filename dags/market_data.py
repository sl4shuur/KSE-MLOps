"""Daily market-data batch: one UTC day of candles, features, and labels for every symbol."""

from datetime import UTC, datetime

# Params: https://airflow.apache.org/docs/apache-airflow/3.3.1/core-concepts/params.html#dag-level-params
# Cron schedules need this timetable to create data intervals (docs/labs/lab-2.pdf, step 3):
# https://airflow.apache.org/docs/apache-airflow/3.3.1/authoring-and-scheduling/timetable.html#crondataintervaltimetable
from airflow.sdk import CronDataIntervalTimetable, Param, chain, dag, get_current_context, task

from cryptosignal.config import get_config
from cryptosignal.etl import steps


def _interval() -> tuple[datetime, datetime]:
    # Context keys: https://airflow.apache.org/docs/apache-airflow/3.3.1/templates-ref.html#variables
    context = get_current_context()
    start, end = context.get("data_interval_start"), context.get("data_interval_end")
    if start is None or end is None:
        raise ValueError("The run has no data interval")
    # Airflow passes pendulum DateTimes, whose differences do not divide by plain timedeltas.
    return (
        datetime.fromtimestamp(start.timestamp(), UTC),
        datetime.fromtimestamp(end.timestamp(), UTC),
    )


@dag(
    schedule=CronDataIntervalTimetable("@daily", timezone="UTC"),
    start_date=datetime(2024, 11, 1, tzinfo=UTC),
    catchup=False,
    max_active_runs=1,
    params={"break_batch": Param(False, type="boolean", description="Corrupt one feature value")},
)
def market_data() -> None:
    @task
    def extract() -> None:
        steps.extract(get_config(), *_interval())

    @task
    def validate() -> None:
        steps.validate(get_config(), *_interval())

    @task
    def transform() -> None:
        break_batch = bool(get_current_context().get("params", {}).get("break_batch"))
        steps.transform(get_config(), *_interval(), break_batch=break_batch)

    @task
    def load() -> None:
        steps.load(get_config(), *_interval())

    @task
    def quality_check() -> None:
        steps.quality_check(get_config(), *_interval())

    chain(extract(), validate(), transform(), load(), quality_check())


market_data()
