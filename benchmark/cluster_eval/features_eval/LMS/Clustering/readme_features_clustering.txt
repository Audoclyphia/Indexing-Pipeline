## Features

- **Secure Authentication & Authorization**: Implements a robust security framework using JWT tokens and Spring Security, featuring user sign-up/sign-in, password hashing, and role-based access control for Admin, Instructor, and Student roles.

- **Comprehensive User & Role Management**: Provides full lifecycle management for all user types (Admins, Instructors, Students) with administrative endpoints for creating, updating, deleting accounts, and managing user roles with validation.

- **Course & Content Management**: Enables instructors to create, update, and delete courses and lessons, manage curriculum content, and upload associated files, forming the core of the academic platform.

- **Interactive Quiz & Assignment System**: Manages the complete workflow for quizzes and assignments, including question bank creation, automated grading, student submissions, and instructor retrieval of results.

- **Real-time Notification System**: Delivers a RESTful API for sending and receiving notifications (including email) with features for marking messages as read, querying by status, and keeping users informed of platform activities.

- **Attendance Tracking with OTP**: Facilitates lesson-level attendance management by generating unique one-time passwords (OTPs) for students to verify their presence, ensuring accurate and secure record-keeping.

- **Centralized Data Persistence**: Leverages a robust JPA-based data access layer with well-defined repositories for all core entities (Users, Courses, Quizzes, Submissions), ensuring reliable data storage and retrieval.

- **Structured API Responses**: Utilizes Data Transfer Objects (DTOs) to provide clean, consistent, and secure API responses, abstracting the underlying database entities and preventing data leakage.