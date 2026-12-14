import json
from datetime import datetime, timezone
from typing import Dict, List, Optional
from werkzeug.security import check_password_hash, generate_password_hash

from database import DEFAULT_DB_PATH, get_connection, get_threshold, log_search, set_threshold_value
from similarity_engine import SimilarityEngine


class User:
    def __init__(
        self,
        userId: Optional[int],
        fullName: str,
        email: str,
        passwordHash: str,
        role: str,
    ) -> None:
        self.userId = userId
        self.fullName = fullName
        self.email = email
        self.passwordHash = passwordHash
        self.role = role

    @classmethod
    def from_row(cls, row) -> Optional["User"]:
        if row is None:
            return None
        mapping = {
            "student": Student,
            "supervisor": Supervisor,
            "admin": Admin,
        }
        target_cls = mapping.get(row["role"], User)
        return target_cls(
            userId=row["user_id"],
            fullName=row["full_name"],
            email=row["email"],
            passwordHash=row["password_hash"],
            role=row["role"],
        )

    @classmethod
    def get_by_id(cls, user_id: int, db_path: str = DEFAULT_DB_PATH) -> Optional["User"]:
        conn = get_connection(db_path)
        try:
            row = conn.execute("SELECT * FROM users WHERE user_id = ?;", (user_id,)).fetchone()
            return cls.from_row(row)
        finally:
            conn.close()

    @classmethod
    def get_by_email(cls, email: str, db_path: str = DEFAULT_DB_PATH) -> Optional["User"]:
        conn = get_connection(db_path)
        try:
            row = conn.execute(
                "SELECT * FROM users WHERE lower(email) = lower(?);",
                (email.strip(),),
            ).fetchone()
            return cls.from_row(row)
        finally:
            conn.close()

    @classmethod
    def register(
        cls,
        full_name: str,
        email: str,
        plain_password: str,
        role: str = "student",
        db_path: str = DEFAULT_DB_PATH,
    ) -> "User":
        if role not in ("student", "supervisor", "admin"):
            raise ValueError("Invalid role specified.")
        password_hash = generate_password_hash(plain_password)
        conn = get_connection(db_path)
        try:
            cur = conn.execute(
                """
                INSERT INTO users (full_name, email, password_hash, role)
                VALUES (?, ?, ?, ?);
                """,
                (full_name.strip(), email.strip().lower(), password_hash, role),
            )
            conn.commit()
            return cls.get_by_id(cur.lastrowid, db_path=db_path)
        finally:
            conn.close()

    def login(self, plain_password: str) -> bool:
        return check_password_hash(self.passwordHash, plain_password)

    def logout(self, session_store: dict) -> None:
        session_store.clear()


class Student(User):
    def searchTopics(self, keywords: str, db_path: str = DEFAULT_DB_PATH) -> List[Dict]:
        topics = Topic.get_all(db_path=db_path)
        engine = SimilarityEngine(threshold=get_threshold(db_path=db_path))
        results = engine.recommend(keywords, topics)
        if self.userId is not None and keywords.strip():
            log_search(self.userId, keywords.strip(), len(results), db_path=db_path)
        return results

    def checkSimilarity(self, proposed_title: str, db_path: str = DEFAULT_DB_PATH) -> Dict:
        topics = Topic.get_all(db_path=db_path)
        engine = SimilarityEngine(threshold=get_threshold(db_path=db_path))
        report = engine.checkSimilarity(proposed_title, topics)
        sim_result = SimilarityResult(
            resultId=None,
            cosineScore=report["cosine_score"],
            jaccardScore=report["jaccard_score"],
            combinedScore=report["combined_score"],
            verdict=report["verdict"],
            matches=report["matches"],
            submissionId=None,
            topicId=report["top_topic_id"],
        )
        report["result_id"] = sim_result.save(db_path=db_path)
        return report

    def submitTopic(
        self,
        proposed_title: str,
        supervisor_id: int,
        db_path: str = DEFAULT_DB_PATH,
    ) -> Dict:
        topics = Topic.get_all(db_path=db_path)
        engine = SimilarityEngine(threshold=get_threshold(db_path=db_path))
        report = engine.checkSimilarity(proposed_title, topics)

        submission = Submission(
            submissionId=None,
            proposedTitle=proposed_title.strip(),
            status="Pending",
            comment="",
            studentId=self.userId,
            supervisorId=supervisor_id,
        )
        submission_id = submission.create(db_path=db_path)

        sim_result = SimilarityResult(
            resultId=None,
            cosineScore=report["cosine_score"],
            jaccardScore=report["jaccard_score"],
            combinedScore=report["combined_score"],
            verdict=report["verdict"],
            matches=report["matches"],
            submissionId=submission_id,
            topicId=report["top_topic_id"],
        )
        sim_result.save(db_path=db_path)
        report["submission_id"] = submission_id
        return report

    def viewStatus(self, db_path: str = DEFAULT_DB_PATH) -> List[Dict]:
        conn = get_connection(db_path)
        try:
            rows = conn.execute(
                """
                SELECT
                    s.submission_id,
                    s.proposed_title,
                    s.status,
                    s.comment,
                    s.submitted_at,
                    u.full_name AS supervisor_name,
                    sr.cosine_score,
                    sr.jaccard_score,
                    sr.combined_score,
                    sr.verdict
                FROM submissions s
                JOIN users u ON s.supervisor_id = u.user_id
                LEFT JOIN similarity_results sr ON sr.submission_id = s.submission_id
                WHERE s.student_id = ?
                ORDER BY s.submission_id DESC;
                """,
                (self.userId,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


class Supervisor(User):
    def searchTopics(self, keywords: str, db_path: str = DEFAULT_DB_PATH) -> List[Dict]:
        topics = Topic.get_all(db_path=db_path)
        engine = SimilarityEngine(threshold=get_threshold(db_path=db_path))
        results = engine.recommend(keywords, topics)
        if self.userId is not None and keywords.strip():
            log_search(self.userId, keywords.strip(), len(results), db_path=db_path)
        return results

    def listAssignedSubmissions(self, db_path: str = DEFAULT_DB_PATH) -> List[Dict]:
        conn = get_connection(db_path)
        try:
            rows = conn.execute(
                """
                SELECT
                    s.submission_id,
                    s.proposed_title,
                    s.status,
                    s.comment,
                    s.submitted_at,
                    u.full_name AS student_name,
                    u.email AS student_email,
                    sr.combined_score,
                    sr.verdict
                FROM submissions s
                JOIN users u ON s.student_id = u.user_id
                LEFT JOIN similarity_results sr ON sr.submission_id = s.submission_id
                WHERE s.supervisor_id = ?
                ORDER BY s.submission_id DESC;
                """,
                (self.userId,),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def reviewSubmission(self, submission_id: int, db_path: str = DEFAULT_DB_PATH) -> Optional[Dict]:
        conn = get_connection(db_path)
        try:
            row = conn.execute(
                """
                SELECT
                    s.submission_id,
                    s.student_id,
                    s.supervisor_id,
                    s.proposed_title,
                    s.status,
                    s.comment,
                    s.submitted_at,
                    u.full_name AS student_name,
                    u.email AS student_email,
                    sr.result_id,
                    sr.cosine_score,
                    sr.jaccard_score,
                    sr.combined_score,
                    sr.verdict,
                    sr.matches_json
                FROM submissions s
                JOIN users u ON s.student_id = u.user_id
                LEFT JOIN similarity_results sr ON sr.submission_id = s.submission_id
                WHERE s.submission_id = ? AND s.supervisor_id = ?;
                """,
                (submission_id, self.userId),
            ).fetchone()
            if not row:
                return None
            data = dict(row)
            data["matches"] = json.loads(data["matches_json"]) if data.get("matches_json") else []
            return data
        finally:
            conn.close()

    def approveTopic(self, submission_id: int, comment: str = "", db_path: str = DEFAULT_DB_PATH) -> bool:
        return Submission.updateStatus(
            submission_id=submission_id,
            supervisor_id=self.userId,
            status="Approved",
            comment=comment,
            db_path=db_path,
        )

    def rejectTopic(self, submission_id: int, comment: str = "", db_path: str = DEFAULT_DB_PATH) -> bool:
        return Submission.updateStatus(
            submission_id=submission_id,
            supervisor_id=self.userId,
            status="Rejected",
            comment=comment,
            db_path=db_path,
        )


class Admin(User):
    def manageUsers(self, db_path: str = DEFAULT_DB_PATH) -> List[Dict]:
        conn = get_connection(db_path)
        try:
            rows = conn.execute(
                "SELECT user_id, full_name, email, role FROM users ORDER BY user_id ASC;"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def deleteUser(self, target_user_id: int, db_path: str = DEFAULT_DB_PATH) -> None:
        if target_user_id == self.userId:
            raise ValueError("Administrator cannot delete their own active account.")
        conn = get_connection(db_path)
        try:
            conn.execute("DELETE FROM users WHERE user_id = ?;", (target_user_id,))
            conn.commit()
        finally:
            conn.close()

    def manageTopics(self, db_path: str = DEFAULT_DB_PATH) -> List[Dict]:
        return Topic.get_all(db_path=db_path)

    def setThreshold(self, new_threshold: float, db_path: str = DEFAULT_DB_PATH) -> None:
        if not (0.0 <= new_threshold <= 1.0):
            raise ValueError("Threshold must be between 0.0 and 1.0.")
        set_threshold_value(new_threshold, db_path=db_path)

    def viewSystemReports(self, db_path: str = DEFAULT_DB_PATH) -> Dict:
        conn = get_connection(db_path)
        try:
            topic_count = conn.execute("SELECT COUNT(*) AS c FROM topics;").fetchone()["c"]
            user_counts = conn.execute(
                "SELECT role, COUNT(*) AS c FROM users GROUP BY role;"
            ).fetchall()
            submission_counts = conn.execute(
                "SELECT status, COUNT(*) AS c FROM submissions GROUP BY status;"
            ).fetchall()
            verdict_counts = conn.execute(
                "SELECT verdict, COUNT(*) AS c FROM similarity_results GROUP BY verdict;"
            ).fetchall()
            recent_checks = conn.execute(
                """
                SELECT
                    sr.result_id,
                    sr.cosine_score,
                    sr.jaccard_score,
                    sr.combined_score,
                    sr.verdict,
                    sr.checked_at,
                    s.proposed_title
                FROM similarity_results sr
                LEFT JOIN submissions s ON sr.submission_id = s.submission_id
                ORDER BY sr.result_id DESC
                LIMIT 20;
                """
            ).fetchall()
            recent_searches = conn.execute(
                """
                SELECT
                    sl.log_id,
                    sl.keywords,
                    sl.results_count,
                    sl.searched_at,
                    u.full_name,
                    u.role
                FROM search_logs sl
                JOIN users u ON sl.user_id = u.user_id
                ORDER BY sl.log_id DESC
                LIMIT 20;
                """
            ).fetchall()

            return {
                "topic_count": topic_count,
                "user_counts": {r["role"]: r["c"] for r in user_counts},
                "submission_counts": {r["status"]: r["c"] for r in submission_counts},
                "verdict_counts": {r["verdict"]: r["c"] for r in verdict_counts},
                "recent_checks": [dict(r) for r in recent_checks],
                "recent_searches": [dict(r) for r in recent_searches],
            }
        finally:
            conn.close()


class Topic:
    def __init__(self, topicId: Optional[int], title: str, sessionYear: str) -> None:
        self.topicId = topicId
        self.title = title
        self.sessionYear = sessionYear

    @classmethod
    def get_all(cls, db_path: str = DEFAULT_DB_PATH) -> List[Dict]:
        conn = get_connection(db_path)
        try:
            rows = conn.execute(
                "SELECT topic_id, title, session_year FROM topics ORDER BY topic_id DESC;"
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def add(self, db_path: str = DEFAULT_DB_PATH) -> int:
        conn = get_connection(db_path)
        try:
            cur = conn.execute(
                "INSERT INTO topics (title, session_year) VALUES (?, ?);",
                (self.title.strip(), self.sessionYear.strip()),
            )
            conn.commit()
            self.topicId = cur.lastrowid
            SimilarityEngine.invalidate_cache()
            return self.topicId
        finally:
            conn.close()

    def update(self, db_path: str = DEFAULT_DB_PATH) -> None:
        if self.topicId is None:
            raise ValueError("topicId is required to update a topic.")
        conn = get_connection(db_path)
        try:
            conn.execute(
                "UPDATE topics SET title = ?, session_year = ? WHERE topic_id = ?;",
                (self.title.strip(), self.sessionYear.strip(), self.topicId),
            )
            conn.commit()
            SimilarityEngine.invalidate_cache()
        finally:
            conn.close()

    @classmethod
    def delete(cls, topic_id: int, db_path: str = DEFAULT_DB_PATH) -> None:
        conn = get_connection(db_path)
        try:
            conn.execute("DELETE FROM topics WHERE topic_id = ?;", (topic_id,))
            conn.commit()
            SimilarityEngine.invalidate_cache()
        finally:
            conn.close()

    @classmethod
    def bulk_add(cls, items: List[tuple], db_path: str = DEFAULT_DB_PATH) -> int:
        if not items:
            return 0
        conn = get_connection(db_path)
        try:
            conn.executemany(
                "INSERT INTO topics (title, session_year) VALUES (?, ?);",
                [(t.strip(), y.strip()) for t, y in items if t.strip()],
            )
            conn.commit()
            SimilarityEngine.invalidate_cache()
            return len(items)
        finally:
            conn.close()


class Submission:
    def __init__(
        self,
        submissionId: Optional[int],
        proposedTitle: str,
        status: str = "Pending",
        comment: str = "",
        studentId: Optional[int] = None,
        supervisorId: Optional[int] = None,
    ) -> None:
        self.submissionId = submissionId
        self.proposedTitle = proposedTitle
        self.status = status
        self.comment = comment
        self.studentId = studentId
        self.supervisorId = supervisorId

    def create(self, db_path: str = DEFAULT_DB_PATH) -> int:
        conn = get_connection(db_path)
        try:
            cur = conn.execute(
                """
                INSERT INTO submissions (
                    student_id, supervisor_id, proposed_title, status, comment, submitted_at
                )
                VALUES (?, ?, ?, ?, ?, ?);
                """,
                (
                    self.studentId,
                    self.supervisorId,
                    self.proposedTitle,
                    self.status,
                    self.comment,
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
            self.submissionId = cur.lastrowid
            return self.submissionId
        finally:
            conn.close()

    @classmethod
    def updateStatus(
        cls,
        submission_id: int,
        supervisor_id: int,
        status: str,
        comment: str = "",
        db_path: str = DEFAULT_DB_PATH,
    ) -> bool:
        if status not in ("Approved", "Rejected"):
            raise ValueError("Status must be Approved or Rejected.")
        conn = get_connection(db_path)
        try:
            cur = conn.execute(
                """
                UPDATE submissions
                SET status = ?, comment = ?
                WHERE submission_id = ? AND supervisor_id = ?;
                """,
                (status, comment.strip(), submission_id, supervisor_id),
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


class SimilarityResult:
    def __init__(
        self,
        resultId: Optional[int],
        cosineScore: float,
        jaccardScore: float,
        combinedScore: float,
        verdict: str,
        matches: List[Dict],
        submissionId: Optional[int] = None,
        topicId: Optional[int] = None,
    ) -> None:
        self.resultId = resultId
        self.cosineScore = cosineScore
        self.jaccardScore = jaccardScore
        self.combinedScore = combinedScore
        self.verdict = verdict
        self.matches = matches
        self.submissionId = submissionId
        self.topicId = topicId

    def save(self, db_path: str = DEFAULT_DB_PATH) -> int:
        conn = get_connection(db_path)
        try:
            cur = conn.execute(
                """
                INSERT INTO similarity_results (
                    submission_id,
                    topic_id,
                    cosine_score,
                    jaccard_score,
                    combined_score,
                    verdict,
                    matches_json,
                    checked_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    self.submissionId,
                    self.topicId,
                    self.cosineScore,
                    self.jaccardScore,
                    self.combinedScore,
                    self.verdict,
                    json.dumps(self.matches),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )
            conn.commit()
            self.resultId = cur.lastrowid
            return self.resultId
        finally:
            conn.close()