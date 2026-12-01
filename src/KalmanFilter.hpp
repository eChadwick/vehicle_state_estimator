#pragma once

#include <Eigen/Dense>  // IWYU pragma: keep
#include <cassert>

namespace KalmanFilterErrors {
inline constexpr const char* AsymmetricErrorCovariance{
    "KalmanFilter initialization failed: Asymmetric error covariance matrix input"};
inline constexpr const char* AsymmetricProcessNoise{
    "KalmanFilter initialization failed: Asymmetric process noise matrix input"};
inline constexpr const char* NonFiniteStateVector{
    "KalmanFilter initialization failed: Non-finite state vector input"};
inline constexpr const char* NonFiniteTransitionMatrix{
    "KalmanFilter initialization failed: Non-finite transition matrix input"};
inline constexpr const char* NonFiniteErrorCovarianceMatrix{
    "KalmanFilter initialization failed: Non-finite transition matrix input"};
inline constexpr const char* NonFiniteProcessNoiseMatrix{
    "KalmanFilter initialization failed: Non-finite process noise matrix input"};
inline constexpr const char* NonFiniteMeasurementMatrix{
    "KalmanFilter initialization failed: Non-finite measurement matrix input"};
inline constexpr const char* NonPositiveSemiDefiniteErrorCovariance{
    "KalmanFilter initialization failed: Non-positve-semi-definite error covariance matrix input"};
inline constexpr const char* NonPositiveSemiDefiniteProcessNoise{
    "KalmanFilter initialization failed: Non-positve-semi-definite process noise matrix input"};
inline constexpr const char* AsymmetricSensorErrorCovariance{
    "KalmanFilter initialization failed: Asymmetric sensor error covariance matrix input"};
inline constexpr const char* NonFiniteSensorErrorCovarianceMatrix{
    "KalmanFilter initialization failed: Non-finite sensor error covariance matrix input"};
inline constexpr const char* NonPositiveDefiniteSensorErrorCovariance{
    "KalmanFilter initialization failed: Non-positive-definite sensor error covariance matrix "
    "input"};
}  // namespace KalmanFilterErrors

template <typename ScalarType, int StateDimension>
class KalmanFilter {
  public:
    using StateSpaceVector = Eigen::Matrix<ScalarType, StateDimension, 1>;
    using StateSpaceMatrix = Eigen::Matrix<ScalarType, StateDimension, StateDimension>;

    KalmanFilter(const StateSpaceVector& stateVector, const StateSpaceMatrix& transitionMatrix,
                 const StateSpaceMatrix& errorCovarianceMatrix,
                 const StateSpaceMatrix& processNoiseMatrix) {
        InitStateVector(stateVector);
        InitTransitionMatrix(transitionMatrix);
        InitErrorCovariance(errorCovarianceMatrix);
        InitProcessNoise(processNoiseMatrix);
    }

    void Predict() {
        mStateVector = mTransitionMatrix * mStateVector;
        mErrorCovarianceMatrix =
            mTransitionMatrix * mErrorCovarianceMatrix * mTransitionMatrix.transpose() +
            mProcessNoiseMatrix;
    }

    template <int SensorDimension>
    void Update(
        const Eigen::Matrix<ScalarType, SensorDimension, 1>& sensorReading,
        const Eigen::Matrix<ScalarType, SensorDimension, SensorDimension>& sensorErrorCovariance,
        const Eigen::Matrix<ScalarType, SensorDimension, StateDimension>& measurementMatrix) {
        // 1. Innovation: y = z - H * x
        const Eigen::Matrix<ScalarType, SensorDimension, 1> z = sensorReading;
        const Eigen::Matrix<ScalarType, SensorDimension, 1> innovation =
            z - measurementMatrix * mStateVector;

        // 2. Innovation covariance: S = H * P * H^T + R
        const Eigen::Matrix<ScalarType, SensorDimension, StateDimension> hp =
            measurementMatrix * mErrorCovarianceMatrix;
        const Eigen::Matrix<ScalarType, SensorDimension, SensorDimension> innovationCov =
            hp * measurementMatrix.transpose() + sensorErrorCovariance;

        // 3. Kalman gain: K = P * H^T * S^{-1} (solved via LDLT without explicit inverse)
        const Eigen::LDLT<Eigen::Matrix<ScalarType, SensorDimension, SensorDimension>> ldlt(
            innovationCov);
        const Eigen::Matrix<ScalarType, StateDimension, SensorDimension> kalmanGain =
            ldlt.solve(measurementMatrix * mErrorCovarianceMatrix.transpose()).transpose();

        // 4. State update: x = x + K * y
        mStateVector += kalmanGain * innovation;

        // 5. Covariance update (Joseph form): P = (I - K * H) * P * (I - K * H)^T + K * R * K^T
        const Eigen::Matrix<ScalarType, StateDimension, StateDimension> iMinusKh =
            Eigen::Matrix<ScalarType, StateDimension, StateDimension>::Identity() -
            kalmanGain * measurementMatrix;
        mErrorCovarianceMatrix = iMinusKh * mErrorCovarianceMatrix * iMinusKh.transpose() +
                                 kalmanGain * sensorErrorCovariance * kalmanGain.transpose();
    }

    const StateSpaceVector& GetStateVector() const { return mStateVector; }

    const StateSpaceMatrix& GetTransitionMatrix() const { return mTransitionMatrix; }

    const StateSpaceMatrix& GetErrorCovarianceMatrix() const { return mErrorCovarianceMatrix; }

    const StateSpaceMatrix& GetProcessNoiseMatrix() const { return mProcessNoiseMatrix; }

  private:
    void InitStateVector(const StateSpaceVector& stateVector) {
        if (!stateVector.allFinite()) {
            throw std::invalid_argument(KalmanFilterErrors::NonFiniteStateVector);
        }

        mStateVector = stateVector;
    }

    void InitTransitionMatrix(const StateSpaceMatrix& transitionMatrix) {
        if (!transitionMatrix.allFinite()) {
            throw std::invalid_argument(KalmanFilterErrors::NonFiniteTransitionMatrix);
        }

        mTransitionMatrix = transitionMatrix;
    }

    void InitErrorCovariance(const StateSpaceMatrix& errorCovarianceMatrix) {
        if (!errorCovarianceMatrix.allFinite()) {
            throw std::invalid_argument(KalmanFilterErrors::NonFiniteErrorCovarianceMatrix);
        }

        if (!errorCovarianceMatrix.isApprox(errorCovarianceMatrix.transpose())) {
            throw std::invalid_argument(KalmanFilterErrors::AsymmetricErrorCovariance);
        }

        Eigen::SelfAdjointEigenSolver<StateSpaceMatrix> solver(errorCovarianceMatrix,
                                                               Eigen::EigenvaluesOnly);
        if (solver.info() != Eigen::Success ||
            solver.eigenvalues().minCoeff() < static_cast<ScalarType>(-1e-6)) {
            throw std::invalid_argument(KalmanFilterErrors::NonPositiveSemiDefiniteErrorCovariance);
        }

        mErrorCovarianceMatrix = errorCovarianceMatrix;
    }

    void InitProcessNoise(const StateSpaceMatrix& processNoiseMatrix) {
        if (!processNoiseMatrix.allFinite()) {
            throw std::invalid_argument(KalmanFilterErrors::NonFiniteProcessNoiseMatrix);
        }

        if (!processNoiseMatrix.isApprox(processNoiseMatrix.transpose())) {
            throw std::invalid_argument(KalmanFilterErrors::AsymmetricProcessNoise);
        }

        Eigen::SelfAdjointEigenSolver<StateSpaceMatrix> solver(processNoiseMatrix,
                                                               Eigen::EigenvaluesOnly);
        if (solver.info() != Eigen::Success ||
            solver.eigenvalues().minCoeff() < static_cast<ScalarType>(-1e-6)) {
            throw std::invalid_argument(KalmanFilterErrors::NonPositiveSemiDefiniteProcessNoise);
        }

        mProcessNoiseMatrix = processNoiseMatrix;
    }

    StateSpaceVector mStateVector;
    StateSpaceMatrix mTransitionMatrix;
    StateSpaceMatrix mErrorCovarianceMatrix;
    StateSpaceMatrix mProcessNoiseMatrix;
};