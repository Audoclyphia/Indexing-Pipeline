"""
Clustering Algorithm Evaluation Dataset — LMS (Learning Management System) Repository
=======================================================================================
10 queries designed to evaluate and compare clustering algorithms against the
LMS Java Spring Boot project (repo_id: AbanobEssam19/test).

Each sample exercises a distinct feature cluster so that recall/precision
differences between algorithms are clearly visible.

Coverage map (question → primary cluster(s)):
  Q1  → CLUSTER:8 + CLUSTER:7 + CLUSTER:6                    (user/role domain models + auth sign-in/sign-up + Spring Security)
  Q2  → CLUSTER:12 + CLUSTER:13 + CLUSTER:6                  (JWT generate/validate + claims extractor + security filter)
  Q3  → CLUSTER:6 + CLUSTER:26                               (Spring Security config + course enrollment + email notifications)
  Q4  → CLUSTER:17 + CLUSTER:5                               (course REST API + response DTOs)
  Q5  → CLUSTER:28 + CLUSTER:16 + CLUSTER:11                 (quiz/question service + course content API + repositories)
  Q6  → CLUSTER:14 + CLUSTER:27 + CLUSTER:11                 (assignment management + submission retrieval + repositories)
  Q7  → CLUSTER:26 + CLUSTER:19 + CLUSTER:5                  (lesson lifecycle + OTP generation + attendance DTO)
  Q8  → CLUSTER:17 + CLUSTER:21 + CLUSTER:18 + CLUSTER:5     (student REST API + user service + repos + DTOs)
  Q9  → CLUSTER:3 + CLUSTER:15 + CLUSTER:22 + CLUSTER:5      (admin deletion + update service + role service + DTOs)
  Q10 → CLUSTER:17 + CLUSTER:21 + CLUSTER:19                 (instructor REST API + user management + detail retrieval)
"""

data_samples = [

    # ── Q1 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How are the different user roles (Admin, Instructor, Student) modelled "
            "in the LMS, and what is the sign-in / sign-up flow for authentication?"
        ),
        "ground_truth_uris": [
            # User/Role domain models
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/user_related/User.java#FILE:User.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/user_related/User.java#CLASS:User",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/user_related/User.java#FUNCTION:User.getAuthorities",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/user_related/User.java#FUNCTION:User.getUsername",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/user_related/Role.java#FILE:Role.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/user_related/Role.java#CLASS:Role",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/user_related/Admin.java#FILE:Admin.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/user_related/Admin.java#CLASS:Admin",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/user_related/Instructor.java#FILE:Instructor.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/user_related/Instructor.java#CLASS:Instructor",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/user_related/Student.java#FILE:Student.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/user_related/Student.java#CLASS:Student",
            # Authentication controller + service
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AuthenticationController.java#FILE:AuthenticationController.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AuthenticationController.java#CLASS:AuthenticationController",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AuthenticationController.java#ENDPOINT:AuthenticationController.signIn",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AuthenticationController.java#ENDPOINT:AuthenticationController.signup",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/AuthenticationService.java#FILE:AuthenticationService.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/AuthenticationService.java#INTERFACE:AuthenticationService",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/AuthenticationServiceImpl.java#FILE:AuthenticationServiceImpl.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/AuthenticationServiceImpl.java#CLASS:AuthenticationServiceImpl",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/AuthenticationServiceImpl.java#FUNCTION:AuthenticationServiceImpl.signIn",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/AuthenticationServiceImpl.java#FUNCTION:AuthenticationServiceImpl.signUp",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dao/response/JwtAuthenticationResponse.java#FILE:JwtAuthenticationResponse.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dao/response/JwtAuthenticationResponse.java#CLASS:JwtAuthenticationResponse",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:8",
            "repo://AbanobEssam19/test#CLUSTER:7",
            "repo://AbanobEssam19/test#CLUSTER:6",
        ],
        "grading_notes": (
            "CLUSTER:8 defines the core data models: the User base entity implementing "
            "Spring Security's UserDetails, the Role enum, and concrete subtypes "
            "(Admin, Instructor, Student) with their relationships. "
            "CLUSTER:7 implements the auth flow: sign-up/sign-in operations that register "
            "accounts, generate JWT tokens, and validate incoming requests. "
            "CLUSTER:6 provides the Spring Security configuration (securityFilterChain, "
            "passwordEncoder, authenticationProvider) that underpins the entire auth system."
        ),
    },

    # ── Q2 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the LMS generate and validate JWT tokens, "
            "and how does the JWT authentication filter intercept HTTP requests?"
        ),
        "ground_truth_uris": [
            # JwtServiceImpl — token generation & validation
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/JwtServiceImpl.java#FILE:JwtServiceImpl.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/JwtServiceImpl.java#CLASS:JwtServiceImpl",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/JwtServiceImpl.java#FUNCTION:JwtServiceImpl.generateToken",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/JwtServiceImpl.java#FUNCTION:JwtServiceImpl.isTokenValid",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/JwtServiceImpl.java#FUNCTION:JwtServiceImpl.extractUserName",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/JwtServiceImpl.java#FUNCTION:JwtServiceImpl.extractRole",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/JwtServiceImpl.java#FUNCTION:JwtServiceImpl.extractAllClaims",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/JwtServiceImpl.java#FUNCTION:JwtServiceImpl.isTokenExpired",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/JwtServiceImpl.java#FUNCTION:JwtServiceImpl.getSigningKeys",
            # JwtService interface
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/JwtService.java#FILE:JwtService.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/JwtService.java#INTERFACE:JwtService",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/JwtService.java#FUNCTION:JwtService.generateToken",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/JwtService.java#FUNCTION:JwtService.extractUserName",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/JwtService.java#FUNCTION:JwtService.extractRole",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/JwtService.java#FUNCTION:JwtService.isTokenValid",
            # JwtAuthenticationFilter
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/config/JwtAuthenticationFilter.java#FILE:JwtAuthenticationFilter.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/config/JwtAuthenticationFilter.java#CLASS:JwtAuthenticationFilter",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/config/JwtAuthenticationFilter.java#FUNCTION:JwtAuthenticationFilter.doFilterInternal",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:12",
            "repo://AbanobEssam19/test#CLUSTER:13",
            "repo://AbanobEssam19/test#CLUSTER:6",
        ],
        "grading_notes": (
            "CLUSTER:12 is the JWT authentication service that generates tokens with a "
            "signing key, validates them, and checks expiry. "
            "CLUSTER:13 provides the JWT claims extractor: flexible utility methods to "
            "pull username, role, expiration, and arbitrary claims from a token. "
            "CLUSTER:6 houses the Spring Security configuration including the "
            "JwtAuthenticationFilter (doFilterInternal), which intercepts every request, "
            "extracts the Bearer token, and populates the SecurityContextHolder."
        ),
    },

    # ── Q3 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How is Spring Security configured in the LMS, and how does the "
            "course enrollment trigger an email notification?"
        ),
        "ground_truth_uris": [
            # SecurityConfig
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/config/SecurityConfig.java#FILE:SecurityConfig.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/config/SecurityConfig.java#CLASS:SecurityConfig",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/config/SecurityConfig.java#FUNCTION:SecurityConfig.securityFilterChain",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/config/SecurityConfig.java#FUNCTION:SecurityConfig.authenticationManager",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/config/SecurityConfig.java#FUNCTION:SecurityConfig.authenticationProvider",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/config/SecurityConfig.java#FUNCTION:SecurityConfig.passwordEncoder",
            # CourseServiceImpl — enroll + email
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/CourseServiceImpl.java#FILE:CourseServiceImpl.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/CourseServiceImpl.java#CLASS:CourseServiceImpl",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/CourseServiceImpl.java#FUNCTION:CourseServiceImpl.enrollInCourse",
            # EmailService
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/EmailService.java#FILE:EmailService.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/EmailService.java#CLASS:EmailService",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/EmailService.java#FUNCTION:EmailService.sendEmail",
            # NotificationController (security-layer notification endpoints)
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/NotificationController.java#FILE:NotificationController.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/NotificationController.java#CLASS:NotificationController",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:6",
            "repo://AbanobEssam19/test#CLUSTER:26",
        ],
        "grading_notes": (
            "CLUSTER:6 provides the comprehensive Spring Security configuration: "
            "securityFilterChain, passwordEncoder, authenticationProvider, and "
            "authenticationManager that enforce role-based access across all endpoints. "
            "CLUSTER:26 manages the complete course and lesson lifecycle, including "
            "enrollInCourse(), which triggers both email and in-app notifications "
            "to students and instructors via EmailService.sendEmail()."
        ),
    },

    # ── Q4 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "What REST endpoints does the CourseController expose, "
            "and what data does the CourseData DTO carry?"
        ),
        "ground_truth_uris": [
            # CourseController
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/CourseController.java#FILE:CourseController.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/CourseController.java#CLASS:CourseController",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/CourseController.java#ENDPOINT:CourseController.addCourse",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/CourseController.java#ENDPOINT:CourseController.deleteCourse",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/CourseController.java#ENDPOINT:CourseController.enrollInCourse",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/CourseController.java#ENDPOINT:CourseController.getAllCourses",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/CourseController.java#ENDPOINT:CourseController.getCourseById",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/CourseController.java#ENDPOINT:CourseController.updateCourse",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/CourseController.java#ENDPOINT:CourseController.uploadFile",
            # CourseService interface
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/CourseService.java#FILE:CourseService.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/CourseService.java#INTERFACE:CourseService",
            # CourseData DTO
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dto/CourseData.java#FILE:CourseData.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dto/CourseData.java#CLASS:CourseData",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:17",
            "repo://AbanobEssam19/test#CLUSTER:5",
        ],
        "grading_notes": (
            "CLUSTER:17 provides the course REST API endpoints (add, delete, enroll, "
            "getAll, getById, update, uploadFile) alongside endpoints for lessons, "
            "instructors, students, and admins. "
            "CLUSTER:5 contains the response DTOs — including CourseData — that structure "
            "and convert API responses for courses, users, attendance, and quizzes."
        ),
    },

    # ── Q5 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the quiz subsystem allow instructors to add questions and quizzes, "
            "and how do students submit quiz answers?"
        ),
        "ground_truth_uris": [
            # QuizController + QuizService + QuizServiceImpl
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/QuizController.java#FILE:QuizController.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/QuizController.java#CLASS:QuizController",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/QuizController.java#ENDPOINT:QuizController.addQuiz",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/QuizController.java#ENDPOINT:QuizController.submitQuiz",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/QuizController.java#ENDPOINT:QuizController.getSubmissions",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/QuizService.java#FILE:QuizService.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/QuizService.java#INTERFACE:QuizService",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/QuizServiceImpl.java#FILE:QuizServiceImpl.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/QuizServiceImpl.java#CLASS:QuizServiceImpl",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/QuizServiceImpl.java#FUNCTION:QuizServiceImpl.addQuiz",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/QuizServiceImpl.java#FUNCTION:QuizServiceImpl.submitQuiz",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/QuizServiceImpl.java#FUNCTION:QuizServiceImpl.getSubmissions",
            # Quiz + QuizSubmission models + DTOs
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/course_related/quiz_related/Quiz.java#FILE:Quiz.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/course_related/quiz_related/Quiz.java#CLASS:Quiz",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/course_related/quiz_related/QuizSubmission.java#FILE:QuizSubmission.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/course_related/quiz_related/QuizSubmission.java#CLASS:QuizSubmission",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dto/QuizSubmissionData.java#FILE:QuizSubmissionData.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dto/QuizSubmissionData.java#CLASS:QuizSubmissionData",
            # Question management
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/QuestionController.java#FILE:QuestionController.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/QuestionController.java#CLASS:QuestionController",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/QuestionController.java#ENDPOINT:QuestionController.addQuestion",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/course_related/quiz_related/Question.java#FILE:Question.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/course_related/quiz_related/Question.java#CLASS:Question",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dto/QuestionData.java#FILE:QuestionData.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dto/QuestionData.java#CLASS:QuestionData",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:28",
            "repo://AbanobEssam19/test#CLUSTER:16",
            "repo://AbanobEssam19/test#CLUSTER:11",
        ],
        "grading_notes": (
            "CLUSTER:28 is the quiz and question service: adds questions to a course's "
            "bank, creates quizzes by randomly selecting questions, submits quizzes, "
            "calculates scores, and generates results via QuizServiceImpl and "
            "QuestionServiceImpl. "
            "CLUSTER:16 exposes the instructor-facing REST endpoints for adding lessons, "
            "questions, and quizzes, as well as student quiz submission and graded-result "
            "retrieval. CLUSTER:11 provides the JPA repositories for quizzes, questions, "
            "quiz submissions, assignments, and assignment submissions."
        ),
    },

    # ── Q6 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How can instructors create assignments, students submit them, "
            "and instructors grade submissions in the LMS?"
        ),
        "ground_truth_uris": [
            # AssignmentController + AssignmentService interface
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AssignmentController.java#FILE:AssignmentController.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AssignmentController.java#CLASS:AssignmentController",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AssignmentController.java#ENDPOINT:AssignmentController.addAssignment",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AssignmentController.java#ENDPOINT:AssignmentController.submitAssignment",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AssignmentController.java#ENDPOINT:AssignmentController.gradeSubmission",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AssignmentController.java#ENDPOINT:AssignmentController.getSubmissions",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/AssignmentService.java#FILE:AssignmentService.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/AssignmentService.java#INTERFACE:AssignmentService",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/AssignmentService.java#FUNCTION:AssignmentService.addAssignment",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/AssignmentService.java#FUNCTION:AssignmentService.submitAssignment",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/AssignmentService.java#FUNCTION:AssignmentService.gradeSubmission",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/AssignmentService.java#FUNCTION:AssignmentService.getSubmissions",
            # AssignmentServiceImpl + models
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/AssignmentServiceImpl.java#FILE:AssignmentServiceImpl.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/AssignmentServiceImpl.java#CLASS:AssignmentServiceImpl",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/AssignmentServiceImpl.java#FUNCTION:AssignmentServiceImpl.addAssignment",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/AssignmentServiceImpl.java#FUNCTION:AssignmentServiceImpl.submitAssignment",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/AssignmentServiceImpl.java#FUNCTION:AssignmentServiceImpl.gradeSubmission",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/course_related/assignment_related/Assignment.java#FILE:Assignment.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/course_related/assignment_related/Assignment.java#CLASS:Assignment",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/course_related/assignment_related/AssignmentSubmission.java#FILE:AssignmentSubmission.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/course_related/assignment_related/AssignmentSubmission.java#CLASS:AssignmentSubmission",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dto/SubmissionResponse.java#FILE:SubmissionResponse.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dto/SubmissionResponse.java#CLASS:SubmissionResponse",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:14",
            "repo://AbanobEssam19/test#CLUSTER:27",
            "repo://AbanobEssam19/test#CLUSTER:11",
        ],
        "grading_notes": (
            "CLUSTER:14 is the assignment management service: enables instructors to "
            "create assignments, students to submit work, with automated grading, "
            "notifications, and response handling via AssignmentServiceImpl. "
            "CLUSTER:27 provides instructor-restricted REST endpoints and service methods "
            "to retrieve all submissions for specific assignments. "
            "CLUSTER:11 supplies the underlying JPA repositories for assignments, "
            "assignment submissions, and related entities."
        ),
    },

    # ── Q7 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the LMS handle lesson attendance, "
            "including OTP generation and attendance data tracking?"
        ),
        "ground_truth_uris": [
            # LessonController + LessonService + LessonServiceImpl
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/LessonController.java#FILE:LessonController.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/LessonController.java#CLASS:LessonController",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/LessonController.java#ENDPOINT:LessonController.addLessonToCourse",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/LessonController.java#ENDPOINT:LessonController.attendLesson",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/LessonController.java#ENDPOINT:LessonController.getLessonsForCourse",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/LessonService.java#FILE:LessonService.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/LessonService.java#INTERFACE:LessonService",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/LessonService.java#FUNCTION:LessonService.addLesson",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/LessonService.java#FUNCTION:LessonService.attendLesson",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/LessonServiceImpl.java#FILE:LessonServiceImpl.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/LessonServiceImpl.java#CLASS:LessonServiceImpl",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/LessonServiceImpl.java#FUNCTION:LessonServiceImpl.attendLesson",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/LessonServiceImpl.java#FUNCTION:LessonServiceImpl.generateOtp",
            # Lesson model with OTP
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/course_related/Lesson.java#FILE:Lesson.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/course_related/Lesson.java#CLASS:Lesson",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/course_related/Lesson.java#FUNCTION:Lesson.getOtp",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/course_related/Lesson.java#FUNCTION:Lesson.setOtp",
            # AttendanceData DTO
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dto/AttendanceData.java#FILE:AttendanceData.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dto/AttendanceData.java#CLASS:AttendanceData",
            # Student — getAttendedLessonIds
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/model/user_related/Student.java#FUNCTION:Student.getAttendedLessonIds",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:26",
            "repo://AbanobEssam19/test#CLUSTER:19",
            "repo://AbanobEssam19/test#CLUSTER:5",
        ],
        "grading_notes": (
            "CLUSTER:26 manages the complete lesson lifecycle: adding lessons to courses, "
            "tracking student attendance via OTP verification, and automatically sending "
            "email and in-app notifications throughout the process. "
            "CLUSTER:19 provides the service layer for retrieving detailed lesson and "
            "course information, including the method to generate and access one-time "
            "passwords (generateOtp) for lesson security. "
            "CLUSTER:5 contains the response DTOs including AttendanceData, which "
            "structures the student ID and OTP needed to record attendance."
        ),
    },

    # ── Q8 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How does the LMS manage students — from the REST API layer "
            "down to the repository — and what information does the student "
            "UserData DTO expose?"
        ),
        "ground_truth_uris": [
            # StudentController
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/StudentController.java#FILE:StudentController.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/StudentController.java#CLASS:StudentController",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/StudentController.java#ENDPOINT:StudentController.addStudent",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/StudentController.java#ENDPOINT:StudentController.deleteStudent",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/StudentController.java#ENDPOINT:StudentController.getAllStudents",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/StudentController.java#ENDPOINT:StudentController.getStudent",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/StudentController.java#ENDPOINT:StudentController.updateStudent",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/StudentService.java#FILE:StudentService.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/StudentService.java#INTERFACE:StudentService",
            # StudentServiceImpl + StudentRepo
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/StudentServiceImpl.java#FILE:StudentServiceImpl.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/StudentServiceImpl.java#CLASS:StudentServiceImpl",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/StudentServiceImpl.java#FUNCTION:StudentServiceImpl.addStudent",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/StudentServiceImpl.java#FUNCTION:StudentServiceImpl.deleteStudent",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/StudentServiceImpl.java#FUNCTION:StudentServiceImpl.getAll",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/StudentServiceImpl.java#FUNCTION:StudentServiceImpl.getStudent",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/StudentServiceImpl.java#FUNCTION:StudentServiceImpl.updateStudent",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/repository/StudentRepo.java#FILE:StudentRepo.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/repository/StudentRepo.java#INTERFACE:StudentRepo",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/repository/StudentRepo.java#FUNCTION:StudentRepo.findByEmail",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/repository/StudentRepo.java#FUNCTION:StudentRepo.deleteById",
            # UserData DTO
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dto/UserData.java#FILE:UserData.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dto/UserData.java#CLASS:UserData",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dto/UserData.java#FUNCTION:UserData.UserData",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:17",
            "repo://AbanobEssam19/test#CLUSTER:21",
            "repo://AbanobEssam19/test#CLUSTER:18",
            "repo://AbanobEssam19/test#CLUSTER:5",
        ],
        "grading_notes": (
            "CLUSTER:17 provides the REST API for student management: add, delete, "
            "getAll, get, and update endpoints alongside course and instructor endpoints. "
            "CLUSTER:21 is the user management service that handles instructor and student "
            "CRUD operations with email uniqueness validation. "
            "CLUSTER:18 supplies the Spring Data JPA repository interfaces (including "
            "StudentRepo with findByEmail and deleteById) for User, Admin, Instructor, "
            "and Student entities. CLUSTER:5 contains the response DTOs — including "
            "UserData — that expose student profile information in API responses."
        ),
    },

    # ── Q9 ───────────────────────────────────────────────────────────────────
    {
        "question": (
            "How are admin users created and managed through the AdminController, "
            "and what DTOs are used for sign-in and sign-up requests?"
        ),
        "ground_truth_uris": [
            # AdminController + AdminService interface
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AdminController.java#FILE:AdminController.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AdminController.java#CLASS:AdminController",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AdminController.java#ENDPOINT:AdminController.addAdmin",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AdminController.java#ENDPOINT:AdminController.deleteAdmin",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AdminController.java#ENDPOINT:AdminController.getAdmin",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AdminController.java#ENDPOINT:AdminController.getAllAdmin",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AdminController.java#ENDPOINT:AdminController.setUserRole",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/AdminController.java#ENDPOINT:AdminController.updateAdmin",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/AdminService.java#FILE:AdminService.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/AdminService.java#INTERFACE:AdminService",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/AdminService.java#FUNCTION:AdminService.addAdmin",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/AdminService.java#FUNCTION:AdminService.setUserRole",
            # AdminServiceImpl + AdminRepo
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/AdminServiceImpl.java#FILE:AdminServiceImpl.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/AdminServiceImpl.java#CLASS:AdminServiceImpl",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/AdminServiceImpl.java#FUNCTION:AdminServiceImpl.addAdmin",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/AdminServiceImpl.java#FUNCTION:AdminServiceImpl.setUserRole",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/repository/AdminRepo.java#FILE:AdminRepo.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/repository/AdminRepo.java#INTERFACE:AdminRepo",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/repository/AdminRepo.java#FUNCTION:AdminRepo.findByEmail",
            # Sign-in / sign-up request DTOs
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dao/request/SignInRequest.java#FILE:SignInRequest.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dao/request/SignInRequest.java#CLASS:SignInRequest",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dao/request/SignUpRequest.java#FILE:SignUpRequest.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/dao/request/SignUpRequest.java#CLASS:SignUpRequest",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:3",
            "repo://AbanobEssam19/test#CLUSTER:15",
            "repo://AbanobEssam19/test#CLUSTER:22",
            "repo://AbanobEssam19/test#CLUSTER:5",
        ],
        "grading_notes": (
            "CLUSTER:3 provides the secure, role-based deletion endpoints for "
            "administrators to remove instructor, admin, and student accounts and courses. "
            "CLUSTER:15 handles admin updates: updating user profiles, grading "
            "submissions, and adding new admins with validation. "
            "CLUSTER:22 is the administrative service for CRUD and role management, "
            "defining the Role enum (USER/ADMIN/STUDENT/INSTRUCTOR) and implementing "
            "setUserRole() by converting user entity types. "
            "CLUSTER:5 contains the response DTOs including SignInRequest and "
            "SignUpRequest that structure authentication data."
        ),
    },

    # ── Q10 ──────────────────────────────────────────────────────────────────
    {
        "question": (
            "How are instructor accounts created, updated, and deleted "
            "through the LMS's REST layer and service implementation?"
        ),
        "ground_truth_uris": [
            # InstructorController (in CLUSTER:14)
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/InstructorController.java#FILE:InstructorController.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/InstructorController.java#CLASS:InstructorController",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/InstructorController.java#ENDPOINT:InstructorController.addInstructor",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/InstructorController.java#ENDPOINT:InstructorController.deleteInstructor",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/InstructorController.java#ENDPOINT:InstructorController.getInstructor",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/InstructorController.java#ENDPOINT:InstructorController.getInstructors",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/controller/InstructorController.java#ENDPOINT:InstructorController.updateInstructor",
            # InstructorService interface (in CLUSTER:14)
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/InstructorService.java#FILE:InstructorService.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/InstructorService.java#INTERFACE:InstructorService",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/InstructorService.java#FUNCTION:InstructorService.addInstructor",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/InstructorService.java#FUNCTION:InstructorService.deleteInstructor",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/InstructorService.java#FUNCTION:InstructorService.getInstructor",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/InstructorService.java#FUNCTION:InstructorService.getAll",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/InstructorService.java#FUNCTION:InstructorService.updateInstructor",
            # InstructorServiceImpl + InstructorRepo (in CLUSTER:19)
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/InstructorServiceImpl.java#FILE:InstructorServiceImpl.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/InstructorServiceImpl.java#CLASS:InstructorServiceImpl",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/InstructorServiceImpl.java#FUNCTION:InstructorServiceImpl.addInstructor",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/InstructorServiceImpl.java#FUNCTION:InstructorServiceImpl.deleteInstructor",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/InstructorServiceImpl.java#FUNCTION:InstructorServiceImpl.getAll",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/InstructorServiceImpl.java#FUNCTION:InstructorServiceImpl.getInstructor",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/service/impl/InstructorServiceImpl.java#FUNCTION:InstructorServiceImpl.updateInstructor",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/repository/InstructorRepo.java#FILE:InstructorRepo.java",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/repository/InstructorRepo.java#INTERFACE:InstructorRepo",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/repository/InstructorRepo.java#FUNCTION:InstructorRepo.findByEmail",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/repository/InstructorRepo.java#FUNCTION:InstructorRepo.findById",
            "repo://AbanobEssam19/test/src/main/java/com/example/lms/repository/InstructorRepo.java#FUNCTION:InstructorRepo.deleteById",
            # Cluster nodes
            "repo://AbanobEssam19/test#CLUSTER:17",
            "repo://AbanobEssam19/test#CLUSTER:21",
            "repo://AbanobEssam19/test#CLUSTER:19",
        ],
        "grading_notes": (
            "CLUSTER:17 provides the REST API endpoints for instructor management "
            "(add, delete, get, getAll, update) alongside other course and user endpoints. "
            "CLUSTER:21 is the user management service that handles instructor CRUD "
            "with email uniqueness validation to prevent duplicate accounts. "
            "CLUSTER:19 provides the detail retrieval service layer containing "
            "InstructorServiceImpl, which delegates to InstructorRepo "
            "(findByEmail, findById, deleteById) for persistence."
        ),
    },
]
