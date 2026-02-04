import os
import json
import uuid
from datetime import date, datetime
from dotenv import load_dotenv
from langchain_community.utilities import SQLDatabase
from langchain.tools import tool
from sqlalchemy import text
import openpyxl

load_dotenv()

# Build the PostgreSQL connection string
def get_db_uri():
    user = os.getenv("POSTGRES_USER")
    password = os.getenv("POSTGRES_PASSWORD")
    host = os.getenv("POSTGRES_HOST")
    port = os.getenv("POSTGRES_PORT")
    db = os.getenv("POSTGRES_DB")
    return f"postgresql://{user}:{password}@{host}:{port}/{db}"

# Initialize the SQL Database connection
# include_tables: List only the tables you want the AI to access
# This limits what the AI can see and query (for security)
db = SQLDatabase.from_uri(
    get_db_uri(),
    schema="employees",  # Specify the schema
    include_tables=["employee", "department", "department_employee", "department_manager", "employee", "salary", "title"],  # Only expose these tables
    sample_rows_in_table_info=3,  # Show 3 sample rows in schema info
)

# Directory for exported files
EXPORT_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "public", "exports")
os.makedirs(EXPORT_DIR, exist_ok=True)


def serialize_value(val):
    """Convert non-JSON-serializable types to strings."""
    if isinstance(val, (date, datetime)):
        return val.isoformat()
    return val


@tool
def get_database_schema() -> str:
    """
    Get the schema of the database tables available.
    Use this FIRST to understand what tables and columns exist before writing SQL queries.

    Returns:
        A description of the database schema including table names, column names, and sample data.
    """
    print("get_database_schema tool being called...")
    return db.get_table_info()


@tool
def run_sql_query(query: str) -> str:
    """
    Execute a SQL query against the database and return results as JSON.

    IMPORTANT RULES:
    - Only use SELECT queries (no INSERT, UPDATE, DELETE, DROP, etc.)
    - Always use LIMIT to restrict results (max 100 rows for exports, 50 for display)
    - Use the schema name: employees.employee (not just employee)

    Args:
        query: A valid PostgreSQL SELECT query.

    Returns:
        JSON string with keys:
        - "columns": list of column names
        - "rows": list of row data (each row is a list)
        - "total_rows": number of rows returned
        - "excel_file": path to Excel file if more than 10 rows (for download)
    """
    print(f"run_sql_query tool being called with query: {query}")

    # Safety check: Only allow SELECT queries
    query_upper = query.strip().upper()
    if not query_upper.startswith("SELECT"):
        return json.dumps({"error": "Only SELECT queries are allowed for safety reasons."})

    # Block dangerous keywords
    dangerous_keywords = ["DROP", "DELETE", "UPDATE", "INSERT", "ALTER", "TRUNCATE", "CREATE"]
    for keyword in dangerous_keywords:
        if keyword in query_upper:
            return json.dumps({"error": f"{keyword} operations are not allowed."})

    try:
        # Execute query with raw connection to get column names
        with db._engine.connect() as conn:
            result = conn.execute(text(query))
            columns = list(result.keys())
            rows = [list(row) for row in result.fetchall()]

        # Serialize dates and other non-JSON types
        rows = [[serialize_value(val) for val in row] for row in rows]

        total_rows = len(rows)
        excel_file = None

        # If more than 10 rows, create Excel file for download
        if total_rows > 10:
            file_id = str(uuid.uuid4())[:8]
            excel_filename = f"query_results_{file_id}.xlsx"
            excel_path = os.path.join(EXPORT_DIR, excel_filename)

            # Create Excel workbook
            wb = openpyxl.Workbook()
            ws = wb.active
            ws.title = "Query Results"

            # Write headers
            ws.append(columns)

            # Write data rows
            for row in rows:
                ws.append(row)

            wb.save(excel_path)
            excel_file = f"/public/exports/{excel_filename}"
            print(f"Excel file created: {excel_path}")

        return json.dumps({
            "columns": columns,
            "rows": rows[:10],  # Only return first 10 rows for display
            "total_rows": total_rows,
            "excel_file": excel_file,
            "showing": min(10, total_rows)
        })

    except Exception as e:
        return json.dumps({"error": f"Query error: {str(e)}"})
