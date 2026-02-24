## Features

- **User & Role Management**: Handles user authentication, registration, and role-based access control (including Admin, Instructor, and Student roles) for a secure and differentiated user experience.
- **Course & Content Management**: Provides robust services for creating and managing courses, lessons, and assignments, allowing instructors to structure and deliver educational content effectively.
- **Interactive Assessments**: Enables the creation and management of quizzes and exams, allowing instructors to assess student knowledge and track performance.
- **Data Persistence Layer**: Utilizes a Spring Data JPA repository layer with custom queries for efficient CRUD operations on all core entities, including Users, Courses, Students, and Instructors.
- **JWT Authentication**: Implements a secure token-based authentication system for stateless user sessions, including token generation, validation, and claim extraction.
- **Notification System**: Includes a dedicated service for managing and retrieving user notifications, keeping students and instructors informed about important updates.
- **File & Resource Handling**: Supports the storage and management of file entities, enabling the attachment of resources to courses, lessons, or assignments.