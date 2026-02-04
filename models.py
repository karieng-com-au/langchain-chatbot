"""Unified Pydantic models for structured chatbot responses."""

from datetime import date
from typing import Literal, Optional
from pydantic import BaseModel, Field


# --- Employee-related models ---

class Employee(BaseModel):
    """Schema for employee data."""
    employee_id: int = Field(description="The employee's unique identifier")
    first_name: str = Field(description="The employee's first name")
    last_name: str = Field(description="The employee's last name")
    date_of_birth: date = Field(description="The employee's date of birth")
    gender: str = Field(description="The employee's gender")
    hire_date: date = Field(description="The date the employee was hired or employed")


class EmployeeWithSalary(BaseModel):
    """Schema for employee with salary information."""
    employee_id: int = Field(description="The employee's unique identifier")
    first_name: str = Field(description="The employee's first name")
    last_name: str = Field(description="The employee's last name")
    current_salary: Optional[int] = Field(default=None, description="Current annual salary in dollars")
    department: Optional[str] = Field(default=None, description="Current department")


class EmployeeTenure(BaseModel):
    """Schema for employee tenure/length of service information."""
    employee_id: int = Field(description="The employee's unique identifier")
    first_name: str = Field(description="The employee's first name")
    last_name: str = Field(description="The employee's last name")
    hire_date: date = Field(description="The date the employee was hired")
    years: int = Field(description="Number of complete years of service")
    months: int = Field(description="Number of additional months beyond complete years")
    days: int = Field(description="Number of additional days beyond complete months")
    total_days: int = Field(description="Total number of days of service")
    is_current: bool = Field(description="Whether the employee is currently employed")


# --- Web search result models ---

class JobResult(BaseModel):
    """Schema for job search results."""
    title: str = Field(description="Job title")
    company: str = Field(description="Company name")
    description: str = Field(description="Job description summary")
    salary_range: Optional[str] = Field(default=None, description="Salary range if available")
    location: str = Field(description="Job location")


class PropertyResult(BaseModel):
    """Schema for real estate property results."""
    address: str = Field(description="Property address")
    price: int = Field(description="Property price in dollars")
    bedrooms: int = Field(description="Number of bedrooms")
    bathrooms: int = Field(description="Number of bathrooms")
    garages: int = Field(description="Number of garage spaces")
    description: str = Field(description="Property description")


# --- Discriminated union response types ---

class EmployeeSearchResponse(BaseModel):
    """Response for employee search queries."""
    response_type: Literal["employee_search"] = "employee_search"
    message: str = Field(description="Summary message about the search results")
    employees: list[Employee] = Field(default_factory=list, description="List of matching employees")


class SalaryLookupResponse(BaseModel):
    """Response for salary lookup queries."""
    response_type: Literal["salary_lookup"] = "salary_lookup"
    message: str = Field(description="Summary message about the salary lookup")
    employee: Optional[EmployeeWithSalary] = Field(default=None, description="Employee with salary info")


class JobSearchResponse(BaseModel):
    """Response for job search queries."""
    response_type: Literal["job_search"] = "job_search"
    message: str = Field(description="Summary message about the job search results")
    jobs: list[JobResult] = Field(default_factory=list, description="List of job results")


class PropertySearchResponse(BaseModel):
    """Response for property/real estate search queries."""
    response_type: Literal["property_search"] = "property_search"
    message: str = Field(description="Summary message about the property search results")
    properties: list[PropertyResult] = Field(default_factory=list, description="List of property results")


class SQLQueryResponse(BaseModel):
    """Response for SQL query results with tabular data."""
    response_type: Literal["sql_query"] = "sql_query"
    message: str = Field(description="Summary message about the query results")
    columns: list[str] = Field(default_factory=list, description="Column names")
    rows: list[list] = Field(default_factory=list, description="Row data (first 10 rows)")
    total_rows: int = Field(default=0, description="Total number of rows")
    excel_file: Optional[str] = Field(default=None, description="Path to Excel file if available")


class TextResponse(BaseModel):
    """Response for general text/conversational queries."""
    response_type: Literal["text"] = "text"
    message: str = Field(description="The text response to the user")


# Unified ChatResponse using discriminated union
ChatResponse = (
    EmployeeSearchResponse
    | SalaryLookupResponse
    | JobSearchResponse
    | PropertySearchResponse
    | SQLQueryResponse
    | TextResponse
)


# Alternative: Single unified response model (more compatible with some LLMs)
class UnifiedChatResponse(BaseModel):
    """A unified response model that works better with LLMs that don't support union types."""
    response_type: Literal["employee_search", "salary_lookup", "job_search", "property_search", "sql_query", "text"] = Field(
        description="The type of response being returned"
    )
    message: str = Field(description="Summary message to display to the user")

    # Optional fields for each response type
    employees: Optional[list[Employee]] = Field(default=None, description="List of employees (for employee_search)")
    employee: Optional[EmployeeWithSalary] = Field(default=None, description="Employee with salary (for salary_lookup)")
    jobs: Optional[list[JobResult]] = Field(default=None, description="List of job results (for job_search)")
    properties: Optional[list[PropertyResult]] = Field(default=None, description="List of properties (for property_search)")
    columns: Optional[list[str]] = Field(default=None, description="Column names (for sql_query)")
    rows: Optional[list[list]] = Field(default=None, description="Row data (for sql_query)")
    total_rows: Optional[int] = Field(default=None, description="Total rows (for sql_query)")
    excel_file: Optional[str] = Field(default=None, description="Excel file path (for sql_query)")
