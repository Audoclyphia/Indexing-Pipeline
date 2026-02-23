## Features

- **JWT Authentication**: Securely authenticate users with token generation, validation, and claim extraction, powered by BCrypt password hashing.
- **User Management**: Manage user entities with roles (e.g., Admin, Student) and store authentication details for a secure system.
- **Course Management**: Create and manage courses with detailed metadata, including titles, descriptions, and relationships to instructors, students, assignments, quizzes, and files.
- **Quiz & Question Engine**: Define and manage quiz questions, create quizzes, and handle student submissions to track performance and grades.
- **Assignment Submissions**: Allow students to submit assignments and store grading information and file references within the system.
- **File Handling**: Upload and manage course-related files, storing metadata such as file names, types, and storage paths.
- **Notification System**: Send and track user notifications, with functionality to mark messages as read.
- **Email Integration**: Send email notifications to users directly through the application using Spring's mail sender.
- **Data Transfer Objects (DTOs)**: Utilize optimized DTOs (e.g., `SubmissionResponse`, `QuestionData`) for clean and efficient communication between the backend and client.
- **Spring Security Integration**: Implement robust security with configured authentication providers, filters, and password encoding for a secure application foundation.