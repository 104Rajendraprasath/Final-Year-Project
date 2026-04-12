public class AlertEscalationJob implements Schedulable {
    public void execute(SchedulableContext sc) {

        List<Security_Alert__c> alerts = [
            SELECT Id, Status__c, CreatedDate
            FROM Security_Alert__c
            WHERE Status__c = 'Pending'
        ];

        for (Security_Alert__c a : alerts) {
            if (Datetime.now().getTime() - a.CreatedDate.getTime() > 10000) {
                a.Status__c = 'Escalated';
            }
        }

        update alerts;
    }
}