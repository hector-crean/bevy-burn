//! Viewport plane representation and operations.
//!
//! This module provides a `NearPlane` struct that represents a camera's near plane
//! as a geometric object in worldspace - essentially a "screen" within the 3D scene.
//! This is particularly useful for probe cameras and scalar field sampling.

use bevy::prelude::*;

use super::traits::CameraNearPlaneExt;

mod error {
    use super::*;
    use thiserror::Error;

    /// Errors that can occur when working with viewport planes and camera projections.
    #[derive(Debug, Error)]
    pub enum NearPlaneError {
        /// The projection type is not supported.
        #[error("Unsupported projection type")]
        UnsupportedProjection,
        
        /// Camera is missing required information.
        #[error("Camera missing required information: {0}")]
        InvalidCameraSetup(String),
        
        /// Failed to calculate plane geometry.
        #[error("Failed to calculate plane geometry: {0}")]
        PlaneCalculationError(String),
        
        /// Coordinate conversion failed.
        #[error("Coordinate conversion failed: {0}")]
        CoordinateConversionError(String),
        
        /// Ray intersection failed.
        #[error("Ray intersection failed: {0}")]
        RayIntersectionError(String),
        
        /// Invalid plane geometry.
        #[error("Invalid plane geometry: {0}")]
        InvalidGeometry(String),
    }

    /// Errors specific to viewport plane creation.
    #[derive(Debug, Error)]
    pub enum PlaneCreationError {
        #[error("Unsupported projection type")]
        UnsupportedProjection,
        
        #[error("Camera viewport size not available")]
        MissingViewportSize,
        
        #[error("Failed to calculate near plane dimensions")]
        DimensionCalculationFailed,
        
        #[error("Invalid projection parameters: {0}")]
        InvalidProjection(String),
    }

    /// Errors for coordinate conversion operations.
    #[derive(Debug, Error)]
    pub enum CoordinateError {
        #[error("Point is outside plane bounds (uv: {0:?})")]
        OutOfBounds(Vec2),
        
        #[error("Invalid viewport size: {0:?}")]
        InvalidViewportSize(Vec2),
        
        #[error("Point not on plane (distance: {0})")]
        NotOnPlane(f32),
    }

    /// Errors for ray intersection operations.
    #[derive(Debug, Error)]
    pub enum IntersectionError {
        #[error("Ray is parallel to plane")]
        ParallelRay,
        
        #[error("Intersection point is outside plane bounds")]
        OutOfBounds,
        
        #[error("No intersection found")]
        NoIntersection,
    }

    // Conversion implementations for convenience
    impl From<PlaneCreationError> for NearPlaneError {
        fn from(err: PlaneCreationError) -> Self {
            match err {
                PlaneCreationError::UnsupportedProjection => NearPlaneError::UnsupportedProjection,
                PlaneCreationError::MissingViewportSize => NearPlaneError::InvalidCameraSetup("viewport size not available".to_string()),
                PlaneCreationError::DimensionCalculationFailed => NearPlaneError::PlaneCalculationError("dimension calculation failed".to_string()),
                PlaneCreationError::InvalidProjection(msg) => NearPlaneError::PlaneCalculationError(msg),
            }
        }
    }

    impl From<CoordinateError> for NearPlaneError {
        fn from(err: CoordinateError) -> Self {
            NearPlaneError::CoordinateConversionError(err.to_string())
        }
    }

    impl From<IntersectionError> for NearPlaneError {
        fn from(err: IntersectionError) -> Self {
            NearPlaneError::RayIntersectionError(err.to_string())
        }
    }
}

// Re-export error types
pub use error::{NearPlaneError, PlaneCreationError, CoordinateError, IntersectionError};

/// Represents a viewport plane in worldspace - a "screen" within the 3D scene.
///
/// This can be used to represent the near plane of a camera as a geometric object
/// that can be sampled, interacted with, and viewed from other cameras.
#[derive(Debug, Clone, PartialEq)]
pub struct NearPlane {
    /// Center point of the plane in worldspace
    pub center: Vec3,
    /// Normal vector pointing away from the camera (plane's forward direction)
    pub normal: Vec3,
    /// Half extents: (half_width, half_height) in world units
    pub half_extents: Vec2,
    /// Right vector in the plane (normalized)
    pub right: Vec3,
    /// Up vector in the plane (normalized)
    pub up: Vec3,
}

impl NearPlane {
    /// Creates a new viewport plane from its geometric properties.
    /// 
    /// # Errors
    /// Returns an error if the geometry is invalid (e.g., zero extents, invalid vectors).
    pub fn new(
        center: Vec3,
        normal: Vec3,
        half_extents: Vec2,
        right: Vec3,
        up: Vec3,
    ) -> Result<Self, NearPlaneError> {
        // Validate extents
        if half_extents.x <= 0.0 || half_extents.y <= 0.0 {
            return Err(NearPlaneError::InvalidGeometry(
                format!("Half extents must be positive, got {:?}", half_extents)
            ));
        }

        // Validate normal
        let normal = normal.normalize();
        if normal.length_squared() < f32::EPSILON {
            return Err(NearPlaneError::InvalidGeometry(
                "Normal vector is zero or invalid".to_string()
            ));
        }

        // Validate and normalize basis vectors
        let right = right.normalize();
        let up = up.normalize();
        
        if right.length_squared() < f32::EPSILON || up.length_squared() < f32::EPSILON {
            return Err(NearPlaneError::InvalidGeometry(
                "Right or up vector is zero or invalid".to_string()
            ));
        }

        // Verify orthogonality (with some tolerance)
        let dot_right_up = right.dot(up);
        let dot_right_normal = right.dot(normal);
        let dot_up_normal = up.dot(normal);
        
        if dot_right_up.abs() > 0.1 || dot_right_normal.abs() > 0.1 || dot_up_normal.abs() > 0.1 {
            return Err(NearPlaneError::InvalidGeometry(
                format!(
                    "Basis vectors are not orthogonal (right·up: {:.3}, right·normal: {:.3}, up·normal: {:.3})",
                    dot_right_up, dot_right_normal, dot_up_normal
                )
            ));
        }

        Ok(Self {
            center,
            normal,
            half_extents,
            right,
            up,
        })
    }

    /// Full width of the plane in world units.
    #[inline]
    pub fn width(&self) -> f32 {
        self.half_extents.x * 2.0
    }

    /// Full height of the plane in world units.
    #[inline]
    pub fn height(&self) -> f32 {
        self.half_extents.y * 2.0
    }

    /// Returns the four corners of the plane in worldspace.
    pub fn corners(&self) -> [Vec3; 4] {
        let right_offset = self.right * self.half_extents.x;
        let up_offset = self.up * self.half_extents.y;
        [
            self.center - right_offset - up_offset, // bottom-left
            self.center + right_offset - up_offset, // bottom-right
            self.center + right_offset + up_offset, // top-right
            self.center - right_offset + up_offset, // top-left
        ]
    }

    /// Converts a point from plane-local coordinates (UV: [0,1]) to worldspace.
    /// UV coordinates: (0,0) is bottom-left, (1,1) is top-right.
    pub fn uv_to_world(&self, uv: Vec2) -> Vec3 {
        // Map [0,1] to [-half_extents, +half_extents]
        let local_x = (uv.x * 2.0 - 1.0) * self.half_extents.x;
        let local_y = (uv.y * 2.0 - 1.0) * self.half_extents.y;
        self.center + self.right * local_x + self.up * local_y
    }

    /// Converts a world position to plane-local UV coordinates [0,1].
    /// 
    /// # Errors
    /// Returns an error if the point cannot be projected onto the plane or is invalid.
    pub fn world_to_uv(&self, world_point: Vec3) -> Result<Vec2, CoordinateError> {
        let to_point = world_point - self.center;
        let local_x = to_point.dot(self.right) / self.half_extents.x;
        let local_y = to_point.dot(self.up) / self.half_extents.y;
        
        // Check if point is on the plane (within tolerance)
        let distance_to_plane = to_point.dot(self.normal).abs();
        if distance_to_plane > 0.01 {
            return Err(CoordinateError::NotOnPlane(distance_to_plane));
        }
        
        // Convert from [-1, 1] to [0, 1]
        let uv = Vec2::new((local_x + 1.0) * 0.5, (local_y + 1.0) * 0.5);
        
        Ok(uv)
    }

    /// Converts a world position to UV coordinates, clamping to [0,1] if out of bounds.
    pub fn world_to_uv_clamped(&self, world_point: Vec3) -> Vec2 {
        self.world_to_uv(world_point).unwrap_or_else(|_| {
            // Fallback: project and clamp
            let to_point = world_point - self.center;
            let local_x = to_point.dot(self.right) / self.half_extents.x;
            let local_y = to_point.dot(self.up) / self.half_extents.y;
            Vec2::new(
                ((local_x + 1.0) * 0.5).clamp(0.0, 1.0),
                ((local_y + 1.0) * 0.5).clamp(0.0, 1.0),
            )
        })
    }

    /// Checks if a world point is within the plane bounds.
    pub fn contains_point(&self, world_point: Vec3, tolerance: f32) -> bool {
        let to_point = world_point - self.center;
        let local_x = to_point.dot(self.right).abs() / self.half_extents.x;
        let local_y = to_point.dot(self.up).abs() / self.half_extents.y;
        let distance_to_plane = to_point.dot(self.normal).abs();
        local_x <= 1.0 && local_y <= 1.0 && distance_to_plane <= tolerance
    }
}

// ============================================================================
// Trait Extensions
// ============================================================================

/// Trait for creating a NearPlane from camera/projection data.
pub trait ToNearPlane {
    /// Creates a NearPlane from this camera setup.
    fn to_near_plane(
        &self,
        camera_transform: &GlobalTransform,
        projection: &Projection,
    ) -> Result<NearPlane, PlaneCreationError>;
}

impl ToNearPlane for Camera {
    fn to_near_plane(
        &self,
        camera_transform: &GlobalTransform,
        projection: &Projection,
    ) -> Result<NearPlane, PlaneCreationError> {
        let (_near, half_width, half_height) = self.near_plane_dimensions(projection)
            .ok_or(PlaneCreationError::DimensionCalculationFailed)?;
        
        let center = self.near_plane_center(camera_transform, projection)
            .ok_or(PlaneCreationError::DimensionCalculationFailed)?;
        
        let forward = camera_transform.forward();
        let right = camera_transform.right();
        let up = camera_transform.up();
        
        NearPlane::new(
            center,
            forward.as_vec3(),
            Vec2::new(half_width, half_height),
            right.as_vec3(),
            up.as_vec3(),
        ).map_err(|e| match e {
            NearPlaneError::InvalidGeometry(msg) => PlaneCreationError::InvalidProjection(msg),
            _ => PlaneCreationError::DimensionCalculationFailed,
        })
    }
}

/// Trait for coordinate conversion operations on NearPlane.
pub trait NearPlaneCoordinateExt {
    /// Converts viewport pixel coordinates to world position on the plane.
    fn viewport_to_world(
        &self,
        viewport_size: Vec2,
        viewport_pos: Vec2,
    ) -> Result<Vec3, CoordinateError>;
    
    /// Converts world position to viewport pixel coordinates.
    fn world_to_viewport(
        &self,
        viewport_size: Vec2,
        world_point: Vec3,
    ) -> Result<Vec2, CoordinateError>;
}

impl NearPlaneCoordinateExt for NearPlane {
    fn viewport_to_world(
        &self,
        viewport_size: Vec2,
        viewport_pos: Vec2,
    ) -> Result<Vec3, CoordinateError> {
        if viewport_size.x <= 0.0 || viewport_size.y <= 0.0 {
            return Err(CoordinateError::InvalidViewportSize(viewport_size));
        }
        
        // Convert viewport pixels to UV [0,1]
        let uv = Vec2::new(
            viewport_pos.x / viewport_size.x,
            viewport_pos.y / viewport_size.y,
        );
        Ok(self.uv_to_world(uv))
    }
    
    fn world_to_viewport(
        &self,
        viewport_size: Vec2,
        world_point: Vec3,
    ) -> Result<Vec2, CoordinateError> {
        if viewport_size.x <= 0.0 || viewport_size.y <= 0.0 {
            return Err(CoordinateError::InvalidViewportSize(viewport_size));
        }
        
        let uv = self.world_to_uv(world_point)?;
        Ok(Vec2::new(
            uv.x * viewport_size.x,
            uv.y * viewport_size.y,
        ))
    }
}

/// Trait for camera alignment operations with NearPlane.
pub trait NearPlaneCameraExt {
    /// Creates a transform that aligns a camera to view from this plane's perspective.
    /// 
    /// The camera will be positioned behind the plane (opposite the normal) at the given distance.
    fn camera_transform(&self, camera_distance: f32) -> Transform;
    
    /// Aligns a camera transform to view this plane as the main viewport.
    /// 
    /// This moves the camera behind the plane to view it head-on.
    fn align_camera(&self, camera_distance: f32) -> Transform {
        self.camera_transform(camera_distance)
    }
}

impl NearPlaneCameraExt for NearPlane {
    fn camera_transform(&self, camera_distance: f32) -> Transform {
        // Position camera behind the plane (opposite normal direction)
        let camera_pos = self.center - self.normal * camera_distance;
        
        // Camera looks at the center of the plane
        Transform::from_translation(camera_pos)
            .looking_at(self.center, self.up)
    }
}

// NOTE: `NearPlaneIntersectionExt` from the original crate was omitted here — it
// depended on the `raycast` module, which is not part of this subset.
