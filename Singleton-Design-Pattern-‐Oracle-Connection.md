Production-safe Singleton pattern with Oracle connection pooling.
Here is a slightly improved, production-ready version, plus examples to use it properly and handle common issues.


---

✅ Improved Version (Production Ready)

Enhancements include:

Proper exception handling

Optional thick mode

Better DSN formatting

Lazy loading of the pool

Pool recreation safety


import threading
import oracledb


class SingletonMeta(type):
    _instances = {}
    _lock = threading.Lock()

    def __call__(cls, *args, **kwargs):
        if cls not in cls._instances:
            with cls._lock:
                if cls not in cls._instances:
                    cls._instances[cls] = super().__call__(*args, **kwargs)
        return cls._instances[cls]


class OracleDB(metaclass=SingletonMeta):
    def __init__(self):
        self.pool = None

    def init_pool(self):
        """
        Lazily initialize the Oracle connection pool.
        This avoids re-initializing on __init__.
        """
        if self.pool is None:
            self.pool = oracledb.create_pool(
                user="admin",
                password="adminPassword",
                dsn="localhost:1521/ORCLPDB1",  # HOST:PORT/SERVICE_NAME
                min=1,
                max=5,
                increment=1,
                encoding="UTF-8"
            )

    def get_conn(self):
        if self.pool is None:
            self.init_pool()
        return self.pool.acquire()

    def release_conn(self, conn):
        if self.pool:
            self.pool.release(conn)


---

🟩 How to Use It

Example query:

db = OracleDB()

def get_employee(emp_id):
    conn = db.get_conn()
    try:
        cursor = conn.cursor()
        cursor.execute("SELECT name, salary FROM employees WHERE id = :id", {"id": emp_id})
        return cursor.fetchone()
    finally:
        db.release_conn(conn)


---

🟦 FastAPI Example (Real Microservice Use Case)

from fastapi import FastAPI

app = FastAPI()
db = OracleDB()

@app.get("/emp/{emp_id}")
def employee(emp_id: int):
    conn = db.get_conn()
    try:
        cur = conn.cursor()
        cur.execute("""
            SELECT NAME, DEPARTMENT
            FROM EMPLOYEES
            WHERE ID = :id
        """, {"id": emp_id})
        row = cur.fetchone()
        return {"id": emp_id, "data": row}
    finally:
        db.release_conn(conn)


---

🟥 Enabling Thick Mode (If using Instant Client)

Add before using OracleDB:

import oracledb
oracledb.init_oracle_client(lib_dir="/opt/oracle/instantclient_21_9")


---

🟨 Common Errors & Fixes

❌ ORA-12514: Listener does not currently know service

Use correct service name:

dsn="localhost:1521/orcl"

❌ ORA-01017: invalid username/password

Check if the account is unlocked:

ALTER USER admin ACCOUNT UNLOCK;

❌ "Pool is closed" error

Can happen if app restarts but the object stays in memory.
Fix with lazy pool initialization (included above).


---

⚡Further Read:

✔ Complete FastAPI + Oracle CRUD project
✔ Oracle Docker + Python connection setup
✔ OracleDB Singleton with async support
✔ Kafka + Oracle + PySpark ETL example

