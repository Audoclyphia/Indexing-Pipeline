## Features

- **Secure Authentication & Authorization**: Implements a robust JWT-based authentication system using BCrypt password hashing and Spring Security. Supports user sign-in and registration, role-based access control (RBAC) for admins, instructors, and students, and token validation for secure API endpoints.

- **Course Management**: Provides a complete REST API for instructors to create, update, delete, and retrieve courses. Enables student enrollment via token and supports file uploads for course resources.

- **Assignment & Quiz Management**: Allows instructors to create assignments and quizzes, add questions to courses, and grade student submissions. Students can submit assignment files and answer quiz questions, with automated grading and submission retrieval.

- **Lesson & Attendance Tracking**: Instructors can add lessons to courses and notify enrolled students. Students verify attendance for lessons using One-Time Passwords (OTP), with a secure session tracking system.

- **Notification System**: A unified service for sending, retrieving, and managing notifications. Users can mark messages as read, and the system supports real-time alerts for course updates, assignments, and lesson notifications.

- **User & Role Management**: Administrators have full CRUD capabilities to manage admin, instructor, and student accounts. This includes creating, updating, deleting users, assigning roles, and validating user data (e.g., email uniqueness).

- **Data Access Layer**: Provides repository interfaces and service layers for persisting and retrieving core entities (users, courses, lessons, assignments, quizzes, submissions). Includes data transfer objects (DTOs) for efficient API communication and serialization.

- **File Upload Service**: A dedicated service for handling file uploads, saving files to the filesystem while persisting metadata (name, type, path) in the database. Provides a clear contract for file storage and retrieval operations.