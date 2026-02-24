## Features

- **Robust Authentication & Authorization**: Implements a comprehensive JWT-based authentication system with Spring Security, supporting user sign-up and sign-in, token generation and validation, and role-based access control (RBAC) for USER, ADMIN, STUDENT, and INSTRUCTOR roles.
- **Comprehensive User Management**: Provides full CRUD operations for managing users, admins, instructors, and students, including role assignment, profile updates, and email-based lookups, all secured by admin-level authorization.
- **Course Management & Content Creation**: Enables instructors and admins to create, update, retrieve, and delete courses, lessons, quizzes, and assignments, with support for question banks and random quiz generation.
- **Student Enrollment & Attendance Tracking**: Manages student enrollment in courses and tracks attendance, providing verification and reporting capabilities for educational workflows.
- **Notification System**: Features a complete notification service with REST endpoints for creating, sending, retrieving, and marking user notifications as read, supporting real-time user communication.
- **Quiz & Assignment Workflow**: Supports the full lifecycle of quizzes and assignments, including creation, student submission, automatic scoring, and grading, integrated with course content.
- **Secure REST API**: Exposes a well-defined REST API for all core operations, with endpoints secured using JWT tokens and Spring Security filters to enforce authorization rules.
- **Data Persistence & Validation**: Offers a data access layer for managing Student, Course, and Instructor entities with validation (e.g., duplicate email checks) and custom queries for efficient data retrieval.