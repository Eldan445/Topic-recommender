import csv
import io
import os
import sqlite3
from datetime import datetime, timedelta, timezone
from functools import wraps
from flask import Flask, abort, flash, g, redirect, render_template, request, session, url_for

from database import DEFAULT_DB_PATH, get_connection, get_threshold, init_db
from models import Admin, Student, Supervisor, Topic, User


def create_app(db_path: str = DEFAULT_DB_PATH) -> Flask:
    app = Flask(__name__)
    app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", os.urandom(32))
    app.config["DB_PATH"] = db_path
    app.config["PERMANENT_SESSION_LIFETIME"] = timedelta(minutes=30)
    app.config["SESSION_COOKIE_HTTPONLY"] = True
    app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
    app.config["SESSION_COOKIE_SECURE"] = os.environ.get("HTTPS_ENABLED", "0") == "1"

    init_db(db_path=db_path)

    @app.before_request
    def load_logged_in_user_and_enforce_timeout():
        g.user = None
        user_id = session.get("user_id")
        if user_id is None:
            return

        now_ts = datetime.now(timezone.utc).timestamp()
        last_active = session.get("last_active")
        timeout_seconds = int(app.config["PERMANENT_SESSION_LIFETIME"].total_seconds())

        if last_active is not None and (now_ts - float(last_active)) > timeout_seconds:
            session.clear()
            flash("Your session expired due to inactivity. Please log in again.", "warning")
            return redirect(url_for("login"))

        session.permanent = True
        session["last_active"] = now_ts
        g.user = User.get_by_id(user_id, db_path=app.config["DB_PATH"])
        if g.user is None:
            session.clear()

    def login_required(view):
        @wraps(view)
        def wrapped_view(**kwargs):
            if g.user is None:
                return redirect(url_for("login"))
            return view(**kwargs)

        return wrapped_view

    def role_required(*allowed_roles):
        def decorator(view):
            @wraps(view)
            def wrapped_view(**kwargs):
                if g.user is None:
                    return redirect(url_for("login"))
                if g.user.role not in allowed_roles:
                    abort(403)
                return view(**kwargs)

            return wrapped_view

        return decorator

    def dashboard_for_role(role: str) -> str:
        if role == "student":
            return url_for("student_recommend")
        if role == "supervisor":
            return url_for("supervisor_submissions")
        return url_for("admin_topics")

    @app.route("/")
    def index():
        if g.user is None:
            return redirect(url_for("login"))
        return redirect(dashboard_for_role(g.user.role))

    # -------------------------------------------------------------------------
    # Process 1.0: Manage Users and Login
    # -------------------------------------------------------------------------
    @app.route("/login", methods=["GET", "POST"])
    def login():
        if g.user is not None:
            return redirect(dashboard_for_role(g.user.role))

        if request.method == "POST":
            email = request.form.get("email", "").strip()
            password = request.form.get("password", "")
            user = User.get_by_email(email, db_path=app.config["DB_PATH"])

            if user is not None and user.login(password):
                session.clear()
                session.permanent = True
                session["user_id"] = user.userId
                session["last_active"] = datetime.now(timezone.utc).timestamp()
                return redirect(dashboard_for_role(user.role))

            flash("Invalid email or password.", "error")

        return render_template("login.html")

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if g.user is not None:
            return redirect(dashboard_for_role(g.user.role))

        if request.method == "POST":
            full_name = request.form.get("full_name", "").strip()
            email = request.form.get("email", "").strip()
            password = request.form.get("password", "")
            role = request.form.get("role", "student").strip()

            if role not in ("student", "supervisor"):
                flash("Self-registration is available for students and supervisors.", "error")
            elif not full_name or not email or len(password) < 6:
                flash("Enter your full name, email, and a password of at least 6 characters.", "error")
            else:
                try:
                    User.register(
                        full_name=full_name,
                        email=email,
                        plain_password=password,
                        role=role,
                        db_path=app.config["DB_PATH"],
                    )
                    flash("Registration successful. Please log in.", "success")
                    return redirect(url_for("login"))
                except sqlite3.IntegrityError:
                    flash("An account with that email already exists.", "error")

        return render_template("register.html")

    @app.route("/logout", methods=["POST"])
    @login_required
    def logout():
        g.user.logout(session)
        flash("You have been logged out.", "info")
        return redirect(url_for("login"))

    # -------------------------------------------------------------------------
    # Student & Supervisor: Process 2.0 Recommend Topics
    # -------------------------------------------------------------------------
    @app.route("/student/recommend", methods=["GET", "POST"])
    @role_required("student")
    def student_recommend():
        keywords = ""
        results = None
        if request.method == "POST":
            keywords = request.form.get("keywords", "").strip()
            if keywords:
                results = g.user.searchTopics(keywords, db_path=app.config["DB_PATH"])
            else:
                flash("Enter at least one keyword to search for topics.", "error")
        return render_template("student_recommend.html", keywords=keywords, results=results)

    @app.route("/supervisor/recommend", methods=["GET", "POST"])
    @role_required("supervisor")
    def supervisor_recommend():
        keywords = ""
        results = None
        if request.method == "POST":
            keywords = request.form.get("keywords", "").strip()
            if keywords:
                results = g.user.searchTopics(keywords, db_path=app.config["DB_PATH"])
            else:
                flash("Enter at least one keyword to search for topics.", "error")
        return render_template("student_recommend.html", keywords=keywords, results=results)

    # -------------------------------------------------------------------------
    # Student: Process 3.0 Check Similarity (Figures 3.5 & 3.6)
    # -------------------------------------------------------------------------
    @app.route("/student/check", methods=["GET", "POST"])
    @role_required("student")
    def student_check():
        proposed_title = request.args.get("title", "").strip()
        report = None
        if request.method == "POST":
            proposed_title = request.form.get("proposed_title", "").strip()
            if not proposed_title:
                flash("Enter a proposed project title to check similarity.", "error")
            else:
                report = g.user.checkSimilarity(proposed_title, db_path=app.config["DB_PATH"])
        return render_template("student_check.html", proposed_title=proposed_title, report=report)

    # -------------------------------------------------------------------------
    # Student: Process 4.0 Submit Proposed Topic & View Status
    # -------------------------------------------------------------------------
    @app.route("/student/submit", methods=["GET", "POST"])
    @role_required("student")
    def student_submit():
        conn = get_connection(app.config["DB_PATH"])
        try:
            supervisors = [
                dict(r)
                for r in conn.execute(
                    "SELECT user_id, full_name, email FROM users WHERE role = 'supervisor' ORDER BY full_name;"
                ).fetchall()
            ]
        finally:
            conn.close()

        proposed_title = request.args.get("title", "").strip()
        selected_supervisor_id = ""
        warning_report = None

        if request.method == "POST":
            proposed_title = request.form.get("proposed_title", "").strip()
            selected_supervisor_id = request.form.get("supervisor_id", "").strip()
            confirm_high = request.form.get("confirm_high", "0") == "1"

            if not proposed_title or not selected_supervisor_id.isdigit():
                flash("Enter your proposed title and select a supervisor.", "error")
            else:
                supervisor_id = int(selected_supervisor_id)
                # Run similarity check first to enforce Figure 3.6 HIGH warning step
                preview_report = g.user.checkSimilarity(proposed_title, db_path=app.config["DB_PATH"])
                if preview_report["verdict"] == "HIGH" and not confirm_high:
                    warning_report = preview_report
                else:
                    g.user.submitTopic(
                        proposed_title=proposed_title,
                        supervisor_id=supervisor_id,
                        db_path=app.config["DB_PATH"],
                    )
                    flash("Topic submitted to your supervisor along with its similarity report.", "success")
                    return redirect(url_for("student_status"))

        return render_template(
            "student_submit.html",
            supervisors=supervisors,
            proposed_title=proposed_title,
            selected_supervisor_id=selected_supervisor_id,
            warning_report=warning_report,
        )

    @app.route("/student/submissions")
    @role_required("student")
    def student_status():
        submissions = g.user.viewStatus(db_path=app.config["DB_PATH"])
        return render_template("student_status.html", submissions=submissions)

    # -------------------------------------------------------------------------
    # Supervisor: Process 4.0 Review Submitted Topics
    # -------------------------------------------------------------------------
    @app.route("/supervisor/submissions")
    @role_required("supervisor")
    def supervisor_submissions():
        submissions = g.user.listAssignedSubmissions(db_path=app.config["DB_PATH"])
        return render_template("supervisor_list.html", submissions=submissions)

    @app.route("/supervisor/review/<int:submission_id>", methods=["GET", "POST"])
    @role_required("supervisor")
    def supervisor_review(submission_id: int):
        submission = g.user.reviewSubmission(submission_id, db_path=app.config["DB_PATH"])
        if submission is None:
            abort(404)

        if request.method == "POST":
            decision = request.form.get("decision", "").strip()
            comment = request.form.get("comment", "").strip()
            if decision == "Approved":
                g.user.approveTopic(submission_id, comment=comment, db_path=app.config["DB_PATH"])
                flash("Topic approved.", "success")
                return redirect(url_for("supervisor_submissions"))
            elif decision == "Rejected":
                g.user.rejectTopic(submission_id, comment=comment, db_path=app.config["DB_PATH"])
                flash("Topic rejected with comment.", "info")
                return redirect(url_for("supervisor_submissions"))
            else:
                flash("Select Approve or Reject.", "error")

        threshold = get_threshold(db_path=app.config["DB_PATH"])
        return render_template(
            "supervisor_review.html",
            submission=submission,
            threshold=threshold,
        )

    # -------------------------------------------------------------------------
    # Admin: Process 1.0 & 5.0 Manage Topics, Users, Threshold, and Reports
    # -------------------------------------------------------------------------
    @app.route("/admin/topics", methods=["GET", "POST"])
    @role_required("admin")
    def admin_topics():
        if request.method == "POST":
            action = request.form.get("action", "")
            if action == "add":
                title = request.form.get("title", "").strip()
                session_year = request.form.get("session_year", "").strip()
                if title and session_year:
                    Topic(None, title, session_year).add(db_path=app.config["DB_PATH"])
                    flash("Topic added to database.", "success")
                else:
                    flash("Both topic title and session year are required.", "error")

            elif action == "edit":
                topic_id = request.form.get("topic_id", "")
                title = request.form.get("title", "").strip()
                session_year = request.form.get("session_year", "").strip()
                if topic_id.isdigit() and title and session_year:
                    Topic(int(topic_id), title, session_year).update(db_path=app.config["DB_PATH"])
                    flash("Topic updated.", "success")
                else:
                    flash("Invalid topic update details.", "error")

            elif action == "delete":
                topic_id = request.form.get("topic_id", "")
                if topic_id.isdigit():
                    Topic.delete(int(topic_id), db_path=app.config["DB_PATH"])
                    flash("Topic deleted.", "info")

            elif action == "bulk_upload":
                uploaded = request.files.get("topics_file")
                default_session = request.form.get("default_session_year", "").strip()
                if not uploaded or not uploaded.filename:
                    flash("Select a CSV or TXT file to upload.", "error")
                else:
                    raw_text = uploaded.read().decode("utf-8", errors="ignore")
                    reader = csv.reader(io.StringIO(raw_text))
                    items = []
                    for row in reader:
                        if not row:
                            continue
                        first = row[0].strip()
                        if not first or first.lower() == "title":
                            continue
                        year = row[1].strip() if len(row) > 1 and row[1].strip() else default_session
                        if year:
                            items.append((first, year))
                    if items:
                        count = Topic.bulk_add(items, db_path=app.config["DB_PATH"])
                        flash(f"Uploaded {count} topics.", "success")
                    else:
                        flash("No valid topic rows found. Include session year in CSV or default field.", "error")

            return redirect(url_for("admin_topics"))

        topics = g.user.manageTopics(db_path=app.config["DB_PATH"])
        return render_template("admin_topics.html", topics=topics)

    @app.route("/admin/users", methods=["GET", "POST"])
    @role_required("admin")
    def admin_users():
        if request.method == "POST":
            action = request.form.get("action", "")
            if action == "add":
                full_name = request.form.get("full_name", "").strip()
                email = request.form.get("email", "").strip()
                password = request.form.get("password", "")
                role = request.form.get("role", "student").strip()
                if not full_name or not email or len(password) < 6 or role not in ("student", "supervisor", "admin"):
                    flash("Provide name, email, valid role, and password (minimum 6 characters).", "error")
                else:
                    try:
                        User.register(full_name, email, password, role, db_path=app.config["DB_PATH"])
                        flash("User added.", "success")
                    except sqlite3.IntegrityError:
                        flash("Email already exists.", "error")
            elif action == "delete":
                target_id = request.form.get("user_id", "")
                if target_id.isdigit():
                    try:
                        g.user.deleteUser(int(target_id), db_path=app.config["DB_PATH"])
                        flash("User removed.", "info")
                    except ValueError as exc:
                        flash(str(exc), "error")

            return redirect(url_for("admin_users"))

        users = g.user.manageUsers(db_path=app.config["DB_PATH"])
        return render_template("admin_users.html", users=users)

    @app.route("/admin/threshold", methods=["GET", "POST"])
    @role_required("admin")
    def admin_threshold():
        if request.method == "POST":
            raw_val = request.form.get("threshold", "").strip()
            try:
                val = float(raw_val)
                g.user.setThreshold(val, db_path=app.config["DB_PATH"])
                flash(f"Similarity threshold updated to {val}.", "success")
                return redirect(url_for("admin_threshold"))
            except ValueError:
                flash("Enter a numeric threshold between 0.0 and 1.0.", "error")

        current_threshold = get_threshold(db_path=app.config["DB_PATH"])
        return render_template("admin_threshold.html", current_threshold=current_threshold)

    @app.route("/admin/reports")
    @role_required("admin")
    def admin_reports():
        report_data = g.user.viewSystemReports(db_path=app.config["DB_PATH"])
        current_threshold = get_threshold(db_path=app.config["DB_PATH"])
        return render_template(
            "admin_reports.html",
            report=report_data,
            current_threshold=current_threshold,
        )

    return app


if __name__ == "__main__":
    application = create_app()
    application.run(host="127.0.0.1", port=5000, debug=False)