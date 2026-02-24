## Features

- **Secure Authentication & Authorization**: Implements JWT-based authentication and integrates with Spring Security to enforce robust, role-based access control for all API endpoints.
- **Comprehensive REST API**: Exposes a complete set of endpoints for user authentication, administrative tasks (user and role management), and the full lifecycle of assignments, from creation to grading.
- **Role-Based User Management**: Features a type-safe user model with distinct roles (e.g., STUDENT, INSTRUCTOR, ADMIN), enabling granular permissions and specialized functionality for different user types.
- **Course & Assignment Lifecycle**: Manages the core educational workflow with dedicated data models for courses, lessons, assignments, and student submissions, providing structured handling of content and coursework.
- **Integrated Quiz System**: Supports the creation and administration of quizzes, including various question types, answers, and student submissions for automated grading and assessment.
- **Data Transfer Objects (DTOs)**: Utilizes a clean architecture with specialized DTOs for API requests and responses, ensuring structured and secure data exchange between the client and server.