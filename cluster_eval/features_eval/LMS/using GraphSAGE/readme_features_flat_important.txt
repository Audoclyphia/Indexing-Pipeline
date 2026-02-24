## Features

- **Secure Authentication**: Implements JWT-based authentication with token generation, validation, and refresh, ensuring secure access for all users.
- **User Management**: Provides interfaces for user, admin, and student operations, including registration, login, role assignment, and retrieval by ID or email.
- **Course Management**: Handles course-related services, including the ability to retrieve instructors associated with specific courses.
- **Content Delivery**: Manages lessons, quizzes, and assignments, allowing for creation, submission, grading, and viewing of educational content.
- **Data Persistence**: Utilizes Spring Data JPA repositories for all core entities (User, Course, Student, Instructor, Admin, Notification), providing robust CRUD operations and custom queries.
- **Notification System**: Features a dedicated repository for managing user notifications, supporting queries by user and read status.
- **Authentication Utilities**: Includes utility functions for handling JWT claims, such as extracting specific claims and managing signing keys for secure token operations.