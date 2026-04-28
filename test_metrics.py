import pandas as pd
import pytest
from metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


@pytest.fixture
def sample_df():
    return pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "HR", "HR", "IT", "IT"],
            "overtime": ["Yes", "No", "Yes", "No", "Yes", "No"],
            "monthly_income": [3000, 6000, 4000, 8000, 5000, 7000],
            "job_satisfaction": [1, 4, 2, 4, 1, 3],
            "attrition": ["Yes", "No", "Yes", "No", "Yes", "No"],
        }
    )


# --- attrition_rate ---

def test_attrition_rate_returns_expected_percent(sample_df):
    # 3 leavers out of 6 employees
    assert attrition_rate(sample_df) == 50.0


def test_attrition_rate_no_leavers():
    df = pd.DataFrame(
        {"employee_id": [1, 2], "attrition": ["No", "No"]}
    )
    assert attrition_rate(df) == 0.0


def test_attrition_rate_all_leavers():
    df = pd.DataFrame(
        {"employee_id": [1, 2], "attrition": ["Yes", "Yes"]}
    )
    assert attrition_rate(df) == 100.0


# --- attrition_by_department ---

def test_attrition_by_department_returns_expected_columns(sample_df):
    result = attrition_by_department(sample_df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_rates(sample_df):
    result = attrition_by_department(sample_df)
    # Each department has 2 employees, 1 leaver → 50% each
    assert (result["attrition_rate"] == 50.0).all()


def test_attrition_by_department_sorted_descending(sample_df):
    result = attrition_by_department(sample_df)
    rates = list(result["attrition_rate"])
    assert rates == sorted(rates, reverse=True)


# --- attrition_by_overtime ---

def test_attrition_by_overtime_returns_expected_columns(sample_df):
    result = attrition_by_overtime(sample_df)
    assert list(result.columns) == ["overtime", "employees", "leavers", "attrition_rate"]


def test_attrition_by_overtime_rates(sample_df):
    result = attrition_by_overtime(sample_df)
    # 3 overtime=Yes employees, all 3 left → 100%
    yes_rate = result.loc[result["overtime"] == "Yes", "attrition_rate"].iloc[0]
    assert yes_rate == 100.0
    # 3 overtime=No employees, none left → 0%
    no_rate = result.loc[result["overtime"] == "No", "attrition_rate"].iloc[0]
    assert no_rate == 0.0


# --- average_income_by_attrition ---

def test_average_income_by_attrition_columns(sample_df):
    result = average_income_by_attrition(sample_df)
    assert list(result.columns) == ["attrition", "avg_monthly_income"]


def test_average_income_by_attrition_values(sample_df):
    result = average_income_by_attrition(sample_df)
    # Leavers: 3000, 4000, 5000 → avg 4000
    leavers_avg = result.loc[result["attrition"] == "Yes", "avg_monthly_income"].iloc[0]
    assert leavers_avg == 4000.0
    # Stayers: 6000, 8000, 7000 → avg 7000
    stayers_avg = result.loc[result["attrition"] == "No", "avg_monthly_income"].iloc[0]
    assert stayers_avg == 7000.0


# --- satisfaction_summary ---

def test_satisfaction_summary_returns_expected_columns(sample_df):
    result = satisfaction_summary(sample_df)
    assert list(result.columns) == ["job_satisfaction", "total_employees", "leavers", "attrition_rate"]


def test_satisfaction_summary_rates_are_valid_percentages(sample_df):
    result = satisfaction_summary(sample_df)
    # Every rate must be between 0 and 100 inclusive
    assert (result["attrition_rate"] >= 0).all()
    assert (result["attrition_rate"] <= 100).all()


def test_satisfaction_summary_rate_uses_group_headcount(sample_df):
    result = satisfaction_summary(sample_df)
    # satisfaction=1: 2 employees (ids 1,5), both left → 100%
    rate_1 = result.loc[result["job_satisfaction"] == 1, "attrition_rate"].iloc[0]
    assert rate_1 == 100.0
    # satisfaction=4: 2 employees (ids 2,4), none left → 0%
    rate_4 = result.loc[result["job_satisfaction"] == 4, "attrition_rate"].iloc[0]
    assert rate_4 == 0.0


def test_satisfaction_summary_sorted_by_satisfaction(sample_df):
    result = satisfaction_summary(sample_df)
    scores = list(result["job_satisfaction"])
    assert scores == sorted(scores)
