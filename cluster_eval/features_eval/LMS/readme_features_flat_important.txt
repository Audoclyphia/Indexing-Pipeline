## Features

- **Secure JWT Authentication**: Generates and validates JSON Web Tokens, extracts claims, and enforces token expiration for stateless user authentication.
- **User & Role Management**: Manages user entities with authentication details and supports role-based access control for different actors (e.g., admins, instructors, students).
- **Course & Content Management**: Creates and organizes courses with associated lessons, quizzes, assignments, and files, supporting rich educational content.
- **Quiz & Question System**: Provides a structured way to create and manage quiz questions, enabling interactive assessments within courses.
- **Assignment Submission & Feedback**: Handles assignment submissions and provides structured responses (DTOs) for seamless data exchange and feedback delivery.
- **File Management**: Stores and manages course-related files with metadata, enabling secure document and resource distribution.
- **Real-time Notifications**: Sends and tracks user notifications with read status, keeping users informed about course updates and activities.
- **Secure Password Handling**: Uses BCrypt for robust password hashing and storage, ensuring user credentials are protected.
- **Email Integration**: Sends automated email notifications to users for various system events and updates.
- **Spring Boot Foundation**: Built on the Spring Boot framework with a clear application entry point, configured security, and modular service layers.