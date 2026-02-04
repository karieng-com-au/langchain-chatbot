import psycopg2
from psycopg2 import OperationalError
from dotenv import load_dotenv
import os
from langchain.tools import tool
from typing import List

# Import shared models from central location
from models import Employee, EmployeeWithSalary, EmployeeTenure
from datetime import date

load_dotenv()

def create_connection(db_name, db_user, db_password, db_host, db_port):
    connection = None
    try:
        connection = psycopg2.connect(
            database=db_name,
            user=db_user,
            password=db_password,
            host=db_host,
            port=db_port
        )
        print("Connection to PostgreSQL DB successful")
    except OperationalError as e:
        print(f"The error '{e}' occurred")
    return connection


@tool
def query_employee_by_id(employee_id: int) -> Employee | None:
    """
    Retrieve employee information by their ID number.

    Args:
        employee_id: The ID number of an employee.

    Returns:
        An Employee object with employee_id, first_name, last_name,
        date_of_birth, gender, and hire_date. Returns None if not found.
    """
    print("query_employee_by_id tool being called ...")
    db_connection = create_connection(
        os.getenv("POSTGRES_DB"),
        os.getenv("POSTGRES_USER"),
        os.getenv("POSTGRES_PASSWORD"),
        os.getenv("POSTGRES_HOST"),
        os.getenv("POSTGRES_PORT")
    )
    if db_connection:
        try:
            cur = db_connection.cursor()
            cur.execute(f"SELECT id,  FROM employees.employee WHERE id={employee_id} LIMIT 1;")
            record = cur.fetchone()
            cur.close()
            db_connection.close()
            if not record:
                return None
            emp_id, dob, first, last, gender, hire = record
            return Employee(
                employee_id=emp_id,
                date_of_birth=dob,
                first_name=first,
                last_name=last,
                gender=gender,
                hire_date=hire,
            )

        except OperationalError as e:
            print(f"The error '{e}' occurred during query execution")

@tool
def query_employee_by_name(name: str) -> List[Employee]:
    """
    Search for employees by their first name or last name.
    Supports full names (e.g., "Ennio Alblas") or partial names (e.g., "Ennio").

    Args:
        name: The first name, last name, or full name to search for.

    Returns:
        A list of Employee objects matching the search criteria.
        Returns an empty list if no employees are found.
    """
    print(f"query_employee_by_name tool being called with name: {name}")
    db_connection = create_connection(
        os.getenv("POSTGRES_DB"),
        os.getenv("POSTGRES_USER"),
        os.getenv("POSTGRES_PASSWORD"),
        os.getenv("POSTGRES_HOST"),
        os.getenv("POSTGRES_PORT")
    )
    if db_connection:
        try:
            cur = db_connection.cursor()
            # Split name into parts to handle full names like "Ennio Alblas"
            name_parts = name.strip().split()

            if len(name_parts) >= 2:
                # Full name provided - search for first AND last name match
                first_name = name_parts[0]
                last_name = name_parts[-1]
                cur.execute(
                    """SELECT * FROM employees.employee
                       WHERE LOWER(first_name) = LOWER(%s) AND LOWER(last_name) = LOWER(%s)
                       LIMIT 10;""",
                    (first_name, last_name)
                )
            else:
                # Single name - search in both first_name and last_name
                cur.execute(
                    """SELECT * FROM employees.employee
                       WHERE LOWER(first_name) = LOWER(%s) OR LOWER(last_name) = LOWER(%s)
                       LIMIT 10;""",
                    (name, name)
                )
            records = cur.fetchall()
            cur.close()
            db_connection.close()
            if not records:
                return []
            return [
                Employee(
                    employee_id=emp_id,
                    date_of_birth=dob,
                    first_name=first,
                    last_name=last,
                    gender=gender,
                    hire_date=hire,
                )
                for emp_id, dob, first, last, gender, hire in records
            ]
        except OperationalError as e:
            print(f"The error '{e}' occurred during query execution")
            return []
    return []

@tool
def get_employee_current_salary(employee_id: int) -> EmployeeWithSalary | str:
    """
    Get an employee's current salary and department by their employee ID.

    Args:
        employee_id: The employee's ID number.

    Returns:
        An EmployeeWithSalary object with employee_id, first_name, last_name,
        current_salary, and department. Returns an error message if not found.
    """
    print(f"get_employee_current_salary tool being called with employee_id: {employee_id}")
    db_connection = create_connection(
        os.getenv("POSTGRES_DB"),
        os.getenv("POSTGRES_USER"),
        os.getenv("POSTGRES_PASSWORD"),
        os.getenv("POSTGRES_HOST"),
        os.getenv("POSTGRES_PORT")
    )
    if not db_connection:
        return "Database connection failed"

    try:
        cur = db_connection.cursor()

        # First check if the employee exists
        cur.execute("SELECT id FROM employees.employee WHERE id = %s", (employee_id,))
        if not cur.fetchone():
            cur.close()
            db_connection.close()
            return f"Employee {employee_id} not found in the database"

        # Get current salary (to_date > CURRENT_DATE)
        cur.execute(
            """SELECT e.id, e.first_name, e.last_name, s.amount, d.dept_name department
               FROM employees.employee e
               JOIN employees.salary s ON e.id = s.employee_id
                    AND s.to_date > CURRENT_DATE
               LEFT JOIN employees.department_employee de ON e.id = de.employee_id
                    AND de.to_date > CURRENT_DATE
               LEFT JOIN employees.department d ON de.department_id = d.id
               WHERE e.id = %s
               ORDER BY s.from_date DESC
               LIMIT 1;""",
            (employee_id,)
        )
        result = cur.fetchone()
        cur.close()
        db_connection.close()

        if not result:
            return f"Employee {employee_id} exists but has no current salary record (all salary records have expired)"

        emp_id, first, last, salary, dept = result
        return EmployeeWithSalary(
            employee_id=emp_id,
            first_name=first,
            last_name=last,
            current_salary=salary,
            department=dept,
        )
    except Exception as e:
        print(f"The error '{e}' occurred during query execution")
        return f"Error retrieving salary: {str(e)}"


@tool
def get_employee_tenure(employee_id: int) -> EmployeeTenure | str:
    """
    Calculate how long an employee has been with the company.

    Args:
        employee_id: The employee's ID number.

    Returns:
        An EmployeeTenure object with years, months, days of service,
        and whether the employee is currently employed.
        Returns an error message if not found.
    """
    print(f"get_employee_tenure tool being called with employee_id: {employee_id}")
    db_connection = create_connection(
        os.getenv("POSTGRES_DB"),
        os.getenv("POSTGRES_USER"),
        os.getenv("POSTGRES_PASSWORD"),
        os.getenv("POSTGRES_HOST"),
        os.getenv("POSTGRES_PORT")
    )
    if not db_connection:
        return "Database connection failed"

    try:
        cur = db_connection.cursor()

        # Get employee info and check if currently employed
        cur.execute(
            """SELECT e.id, e.first_name, e.last_name, e.hire_date,
                      CASE WHEN de.to_date > CURRENT_DATE THEN true ELSE false END as is_current
               FROM employees.employee e
               LEFT JOIN employees.department_employee de ON e.id = de.employee_id
                    AND de.to_date = (SELECT MAX(to_date) FROM employees.department_employee WHERE employee_id = e.id)
               WHERE e.id = %s
               LIMIT 1;""",
            (employee_id,)
        )
        result = cur.fetchone()
        cur.close()
        db_connection.close()

        if not result:
            return f"Employee {employee_id} not found in the database"

        emp_id, first, last, hire_date, is_current = result
        today = date.today()

        # Calculate tenure
        total_days = (today - hire_date).days

        # Calculate years, months, days
        years = total_days // 365
        remaining_days = total_days % 365
        months = remaining_days // 30
        days = remaining_days % 30

        return EmployeeTenure(
            employee_id=emp_id,
            first_name=first,
            last_name=last,
            hire_date=hire_date,
            years=years,
            months=months,
            days=days,
            total_days=total_days,
            is_current=is_current if is_current is not None else False,
        )
    except Exception as e:
        print(f"The error '{e}' occurred during query execution")
        return f"Error calculating tenure: {str(e)}"
