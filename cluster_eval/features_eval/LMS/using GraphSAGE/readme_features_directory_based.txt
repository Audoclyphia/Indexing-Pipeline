## Features

- **Spring Boot Foundation**: Provides a robust entry point for bootstrapping and launching the Spring Boot application, ensuring a solid and scalable foundation.
- **Secure Authentication**: Implements a JWT-based authentication and authorization system with a configurable security filter chain, protecting API endpoints and managing user sessions.
- **Comprehensive Admin & Assignment Management**: Enables administrators to manage user roles and perform CRUD operations, while supporting the full assignment lifecycle—including creation, submission, and grading.
- **Structured Data Transfer**: Utilizes Data Transfer Objects (DTOs) to standardize request and response payloads for authentication, attendance, courses, and quizzes, ensuring clean API contracts.
- **Unified Data Models**: Features a rich domain model covering courses, assignments, quizzes, user roles, and notifications, establishing clear relationships and lifecycle tracking for all educational content.
- **Persistent Data Layer**: Provides unified repository interfaces for core entities (Admin, Assignment, Submission), enabling consistent and efficient database operations.
- **Modular Service Layer**: Offers dedicated service interfaces and implementations for admin, assignment, and authentication logic, encapsulating business rules and operations.