import os
import sqlite3
from datetime import datetime, timezone
from werkzeug.security import generate_password_hash

DEFAULT_DB_PATH = os.environ.get("TOPIC_SYSTEM_DB", "topic_system.db")

INITIAL_SUPERVISORS = [
    ("Prof. Danjuma Bala Yakubu", "d.yakubu@fuwukari.edu.ng"),
    ("Dr. Amina Hauwa Suleiman", "a.suleiman@fuwukari.edu.ng"),
    ("Dr. Terkura Emmanuel Agber", "t.agber@fuwukari.edu.ng"),
    ("Dr. Zainab Musa Abdullahi", "z.abdullahi@fuwukari.edu.ng"),
    ("Dr. Chukwuma Godwin Okafor", "c.okafor@fuwukari.edu.ng"),
    ("Mal. Ibrahim Tanko Garba", "i.garba@fuwukari.edu.ng"),
]

INITIAL_TOPICS = [
    ("Design and Implementation of a Web-Based Student Attendance Management System Using QR Code", "2020/2021"),
    ("Automated Timetable Scheduling System for Tertiary Institutions Using Genetic Algorithm", "2020/2021"),
    ("Design and Implementation of an Online Clearance System for Graduating Students", "2020/2021"),
    ("Web-Based Hospital Patient Record and Appointment Management System", "2020/2021"),
    ("Design and Implementation of a Computer-Based Examination and Automated Grading Portal", "2020/2021"),
    ("Campus Hostel Allocation and Maintenance Tracking Web Application", "2020/2021"),
    ("Design and Implementation of an Electronic Voting System with Two-Factor Authentication", "2020/2021"),
    ("Inventory Control and Point-of-Sale Management System for Small Retail Enterprises", "2020/2021"),
    ("Design and Implementation of an Online Library Catalogue and Book Reservation System", "2021/2022"),
    ("Predictive Analytics Model for Student Academic Performance Using Machine Learning", "2021/2022"),
    ("Design and Implementation of a Web-Based Alumni Tracking and Networking Portal", "2021/2022"),
    ("Mobile Application for Campus Navigation and Lecture Venue Locator", "2021/2022"),
    ("Design and Implementation of an Automated Payroll and Leave Management System", "2021/2022"),
    ("Crime Hotspot Mapping and Analysis System Using Geographic Information Data", "2021/2022"),
    ("Web-Based SIWES Placement Supervision and Digital Logbook System", "2021/2022"),
    ("Design and Implementation of a Blood Bank Donor Matching and Inventory Portal", "2021/2022"),
    ("Sentiment Analysis of Social Media Posts on Public Health Campaigns Using Naive Bayes", "2021/2022"),
    ("Design and Implementation of a Fleet Tracking and Fuel Monitoring Web System", "2022/2023"),
    ("Credit Card Fraud Detection System Using Random Forest and Gradient Boosting", "2022/2023"),
    ("Design and Implementation of an Online Course Registration and Result Processing Portal", "2022/2023"),
    ("Smart Agricultural Crop Disease Detection Mobile Application Using Convolutional Neural Networks", "2022/2023"),
    ("Design and Implementation of a Helpdesk Ticketing and IT Asset Management System", "2022/2023"),
    ("Automated Plagiarism Detection Tool for Academic Reports Using Cosine Similarity", "2022/2023"),
    ("Design and Implementation of a Web-Based Cooperative Society Thrift and Loan System", "2022/2023"),
    ("Network Intrusion Detection System Using Support Vector Machines", "2022/2023"),
    ("Design and Implementation of an E-Commerce Escrow Payment Platform for Campus Students", "2022/2023"),
    ("Facial Recognition Biometric Door Access Control System Using OpenCV", "2023/2024"),
    ("Design and Implementation of a Cloud-Based Electronic Medical Prescription System", "2023/2024"),
    ("Heart Disease Risk Prediction Web Application Using Logistic Regression and Decision Trees", "2023/2024"),
    ("Design and Implementation of a Real-Time Campus Shuttle Tracking System", "2023/2024"),
    ("Automated Resume Screening and Candidate Ranking System Using Natural Language Processing", "2023/2024"),
    ("Design and Implementation of a Blockchain-Based Academic Certificate Verification System", "2023/2024"),
    ("Phishing Website URL Detection Browser Extension Using Machine Learning", "2023/2024"),
    ("Design and Implementation of a Departmental Digital Archive and Repository System", "2023/2024"),
    ("Diabetes Mellitus Early Diagnosis Support System Using Ensemble Learning", "2023/2024"),
    ("Design and Implementation of a Smart Home Energy Consumption Monitoring Dashboard", "2024/2025"),
    ("Fake News Detection in Online News Articles Using TF-IDF and Passive Aggressive Classifier", "2024/2025"),
    ("Design and Implementation of a Web-Based Project Supervisor Allocation System", "2024/2025"),
    ("Steganographic Secure File Transmission System Using LSB and AES Encryption", "2024/2025"),
    ("Design and Implementation of an AI-Powered Student Academic Advising Chatbot", "2024/2025"),
    ("Electricity Load Forecasting Model for Microgrids Using Long Short-Term Memory Networks", "2024/2025"),
    ("Design and Implementation of a Zero-Trust Role-Based Access Control Web Portal", "2024/2025"),
    ("Customer Churn Prediction System for Telecommunications Using XGBoost", "2024/2025"),
    ("Design and Implementation of a Multi-Factor Authenticated Online Banking Portal", "2024/2025"),
    ("Automated Essay Scoring System Using Lexical and Syntactic Text Features", "2025/2026"),
    ("Design and Implementation of a Peer-to-Peer Offline Campus Messaging Application", "2025/2026"),
    ("Malaria Parasite Detection from Blood Smear Images Using Deep Learning", "2025/2026"),
    ("Design and Implementation of a Content-Based Final Year Project Topic Recommender System", "2025/2026"),
    ("Spam SMS and Email Filtering System Using Multinomial Naive Bayes", "2025/2026"),
    ("Design and Implementation of an IoT-Based Water Quality Monitoring and Alert System", "2025/2026"),
]


def get_connection(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str = DEFAULT_DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS users (
                user_id INTEGER PRIMARY KEY AUTOINCREMENT,
                full_name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('student', 'supervisor', 'admin'))
            );

            CREATE TABLE IF NOT EXISTS topics (
                topic_id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                session_year TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS submissions (
                submission_id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id INTEGER NOT NULL,
                supervisor_id INTEGER NOT NULL,
                proposed_title TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'Pending'
                    CHECK(status IN ('Pending', 'Approved', 'Rejected')),
                comment TEXT NOT NULL DEFAULT '',
                submitted_at TEXT NOT NULL,
                FOREIGN KEY (student_id) REFERENCES users(user_id) ON DELETE CASCADE,
                FOREIGN KEY (supervisor_id) REFERENCES users(user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS similarity_results (
                result_id INTEGER PRIMARY KEY AUTOINCREMENT,
                submission_id INTEGER,
                topic_id INTEGER,
                cosine_score REAL NOT NULL,
                jaccard_score REAL NOT NULL,
                combined_score REAL NOT NULL,
                verdict TEXT NOT NULL CHECK(verdict IN ('HIGH', 'LOW')),
                matches_json TEXT NOT NULL,
                checked_at TEXT NOT NULL,
                FOREIGN KEY (submission_id) REFERENCES submissions(submission_id) ON DELETE CASCADE,
                FOREIGN KEY (topic_id) REFERENCES topics(topic_id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS search_logs (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                keywords TEXT NOT NULL,
                results_count INTEGER NOT NULL,
                searched_at TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(user_id) ON DELETE CASCADE
            );

            CREATE TABLE IF NOT EXISTS settings (
                setting_key TEXT PRIMARY KEY,
                setting_value TEXT NOT NULL
            );
            """
        )

        # Default similarity threshold starting at 0.5
        conn.execute(
            """
            INSERT OR IGNORE INTO settings (setting_key, setting_value)
            VALUES ('similarity_threshold', '0.5');
            """
        )

        # Seed initial administrator account if none exists
        admin_exists = conn.execute(
            "SELECT 1 FROM users WHERE role = 'admin' LIMIT 1;"
        ).fetchone()
        if not admin_exists:
            default_admin_pw = os.environ.get("DEFAULT_ADMIN_PASSWORD", "Admin@12345")
            conn.execute(
                """
                INSERT INTO users (full_name, email, password_hash, role)
                VALUES (?, ?, ?, 'admin');
                """,
                (
                    "Department Administrator",
                    "admin@fuwukari.edu.ng",
                    generate_password_hash(default_admin_pw),
                ),
            )

        # Seed sample departmental supervisors if none exist
        supervisor_exists = conn.execute(
            "SELECT 1 FROM users WHERE role = 'supervisor' LIMIT 1;"
        ).fetchone()
        if not supervisor_exists:
            default_sup_pw = os.environ.get("DEFAULT_SUPERVISOR_PASSWORD", "Supervisor@123")
            hashed_sup_pw = generate_password_hash(default_sup_pw)
            conn.executemany(
                """
                INSERT INTO users (full_name, email, password_hash, role)
                VALUES (?, ?, ?, 'supervisor');
                """,
                [(name, email, hashed_sup_pw) for name, email in INITIAL_SUPERVISORS],
            )

        # Seed 50 Computer Science project topics if the topics table is empty
        topic_count = conn.execute("SELECT COUNT(*) AS c FROM topics;").fetchone()["c"]
        if topic_count == 0:
            conn.executemany(
                "INSERT INTO topics (title, session_year) VALUES (?, ?);",
                INITIAL_TOPICS,
            )

        conn.commit()
    finally:
        conn.close()


def get_threshold(db_path: str = DEFAULT_DB_PATH) -> float:
    conn = get_connection(db_path)
    try:
        row = conn.execute(
            "SELECT setting_value FROM settings WHERE setting_key = 'similarity_threshold';"
        ).fetchone()
        return float(row["setting_value"]) if row else 0.5
    finally:
        conn.close()


def set_threshold_value(threshold: float, db_path: str = DEFAULT_DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO settings (setting_key, setting_value)
            VALUES ('similarity_threshold', ?)
            ON CONFLICT(setting_key) DO UPDATE SET setting_value = excluded.setting_value;
            """,
            (f"{threshold:.4f}".rstrip("0").rstrip("."),),
        )
        conn.commit()
    finally:
        conn.close()


def log_search(user_id: int, keywords: str, results_count: int, db_path: str = DEFAULT_DB_PATH) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO search_logs (user_id, keywords, results_count, searched_at)
            VALUES (?, ?, ?, ?);
            """,
            (user_id, keywords, results_count, datetime.now(timezone.utc).isoformat()),
        )
        conn.commit()
    finally:
        conn.close()