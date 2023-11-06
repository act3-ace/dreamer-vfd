#!/bin/bash -e
NEXT_RELEASE="$1"

# Update Poetry version if lock file exists
if [ -f poetry.lock ]; then
    poetry version "${NEXT_RELEASE}"
    poetry export -f requirements.txt -o requirements.dep.txt --with jupyter,lint,test,docs,server,tensor,ace-hub
fi

# Update Version file if it exists
if [ -f VERSION ]; then
    echo "${NEXT_RELEASE}" > VERSION
fi

sed -ri "s,image: :.*,image: :${NEXT_RELEASE}," k8s/server/deployment.yml
