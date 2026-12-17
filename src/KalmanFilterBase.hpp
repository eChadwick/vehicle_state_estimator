#pragma once

#include <Eigen/Dense>  // IWYU pragma: keep
#include <cassert>
#include <stdexcept>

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
    "KalmanFilter initialization failed: Non-finite error covariance matrix input"};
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

template <typename Derived, typename ScalarType, int StateDimension>
class KalmanFilterBase {
  public:
    using StateSpaceVector = Eigen::Matrix<ScalarType, StateDimension, 1>;
    using StateSpaceMatrix = Eigen::Matrix<ScalarType, StateDimension, StateDimension>;

    const StateSpaceVector& GetStateVector() const { return mStateVector; }

    const StateSpaceMatrix& GetErrorCovarianceMatrix() const { return mErrorCovarianceMatrix; }

    const StateSpaceMatrix& GetProcessNoiseMatrix() const { return mProcessNoiseMatrix; }

    template <int SensorDimension>
    void Update(
        const Eigen::Matrix<ScalarType, SensorDimension, 1>& sensorReading,
        const Eigen::Matrix<ScalarType, SensorDimension, SensorDimension>& sensorErrorCovariance,
        const Eigen::Matrix<ScalarType, SensorDimension, StateDimension>& measurementMatrix) {
        // 1. Innovation: y = z - H * x
        const Eigen::Matrix<ScalarType, SensorDimension, 1> z = sensorReading;
        const Eigen::Matrix<ScalarType, SensorDimension, 1> innovation =
            z - measurementMatrix * this->mStateVector;

        // 2. Innovation covariance: S = H * P * H^T + R
        const Eigen::Matrix<ScalarType, SensorDimension, StateDimension> hp =
            measurementMatrix * this->mErrorCovarianceMatrix;
        const Eigen::Matrix<ScalarType, SensorDimension, SensorDimension> innovationCov =
            hp * measurementMatrix.transpose() + sensorErrorCovariance;

        // 3. Kalman gain: K = P * H^T * S^{-1} (solved via LDLT without explicit inverse)
        const Eigen::LDLT<Eigen::Matrix<ScalarType, SensorDimension, SensorDimension>> ldlt(
            innovationCov);
        const Eigen::Matrix<ScalarType, StateDimension, SensorDimension> kalmanGain =
            ldlt.solve(measurementMatrix * this->mErrorCovarianceMatrix.transpose()).transpose();

        // 4. State update: x = x + K * y
        this->mStateVector += kalmanGain * innovation;

        // 5. Covariance update (Joseph form): P = (I - K * H) * P * (I - K * H)^T + K * R * K^T
        const Eigen::Matrix<ScalarType, StateDimension, StateDimension> iMinusKh =
            StateSpaceMatrix::Identity() - kalmanGain * measurementMatrix;
        this->mErrorCovarianceMatrix =
            iMinusKh * this->mErrorCovarianceMatrix * iMinusKh.transpose() +
            kalmanGain * sensorErrorCovariance * kalmanGain.transpose();
    }

  protected:
    KalmanFilterBase(const StateSpaceVector& stateVector,
                     const StateSpaceMatrix& errorCovarianceMatrix,
                     const StateSpaceMatrix& processNoiseMatrix) {
        InitStateVector(stateVector);
        InitErrorCovariance(errorCovarianceMatrix);
        InitProcessNoise(processNoiseMatrix);
    }

    StateSpaceVector mStateVector;
    StateSpaceMatrix mErrorCovarianceMatrix;
    StateSpaceMatrix mProcessNoiseMatrix;

  private:
    void InitStateVector(const StateSpaceVector& stateVector) {
        if (!stateVector.allFinite()) {
            throw std::invalid_argument(KalmanFilterErrors::NonFiniteStateVector);
        }

        mStateVector = stateVector;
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
};