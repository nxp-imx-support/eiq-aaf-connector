pipeline {
    agent any

    environment {
        TARGET_IP = credentials('board_ip')
        TARGET_USER = "root"
        PROJECT = "eiq-aaf"
        APP_DIR = "/${TARGET_USER}/${PROJECT}"
        COMPONENT = "connector"
        SUBPROJECT = "${PROJECT}-${COMPONENT}"
        VERSION = "1.0.0"
        ARCH = "arm64"
    }

    stages {

        stage('Build Container') {
            steps {
                sh '''
                    docker buildx build --platform linux/arm64 -t ${SUBPROJECT}:${ARCH}-${VERSION} --load .
                    docker save ${SUBPROJECT}:${ARCH}-${VERSION} | gzip > ${SUBPROJECT}_${ARCH}_${VERSION}_${BUILD_NUMBER}.tar.gz
                '''
            }
        }

        stage('Deploy to Target') {
            steps {
                sh '''
                    ssh ${TARGET_USER}@${TARGET_IP} "mkdir -p ${APP_DIR}/composer-files"
                    ssh ${TARGET_USER}@${TARGET_IP} "mkdir -p ${APP_DIR}/docker-images"
                    scp ${SUBPROJECT}_${ARCH}_${VERSION}_${BUILD_NUMBER}.tar.gz ${TARGET_USER}@${TARGET_IP}:${APP_DIR}/docker-images
                    scp tests/docker-compose-board-test-${COMPONENT}.yaml ${TARGET_USER}@${TARGET_IP}:${APP_DIR}/composer-files
                '''
            }
        }

        stage('Run Tests') {
            steps {
                sh '''
                    mkdir -p logs/
                    ssh -o ServerAliveInterval=60 -o ServerAliveCountMax=5 ${TARGET_USER}@${TARGET_IP} "docker load < ${APP_DIR}/docker-images/${SUBPROJECT}_${ARCH}_${VERSION}_${BUILD_NUMBER}.tar.gz && BUILD_NUMBER=${BUILD_NUMBER} docker compose -f ${APP_DIR}/composer-files/docker-compose-board-test-${COMPONENT}.yaml --project-directory ${APP_DIR} up -d && docker wait ${COMPONENT}-test"
                    scp ${TARGET_USER}@${TARGET_IP}:${APP_DIR}/docker-volumes/${COMPONENT}/logs/pytest_report_${BUILD_NUMBER}.xml logs/
                '''
            }
        }
    }

    post {
        always {
            sh '''
               rm ${SUBPROJECT}_${ARCH}_${VERSION}_${BUILD_NUMBER}.tar.gz
               ssh ${TARGET_USER}@${TARGET_IP} "rm ${APP_DIR}/docker-images/*"
               ssh ${TARGET_USER}@${TARGET_IP} "BUILD_NUMBER=${BUILD_NUMBER} docker compose -f ${APP_DIR}/composer-files/docker-compose-board-test-${COMPONENT}.yaml --project-directory ${APP_DIR} down -v --remove-orphans && docker network prune -f && docker rmi ${SUBPROJECT}:${ARCH}-${VERSION}"
               ssh ${TARGET_USER}@${TARGET_IP} "docker stop \$(docker ps -a -q) || true && docker system prune -a -f || true"
            '''
            junit "logs/pytest_report_${BUILD_NUMBER}.xml"
        }
    }
}
